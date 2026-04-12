"""
lidar_sensor.py — Fast Vectorised 2-D LiDAR via Numpy Ray Casting

Instead of a Python for-loop per beam, ALL beams are marched simultaneously
using numpy broadcasting — ~20x faster than the naive loop version.
"""

import numpy as np


class LidarSensor:
    def __init__(self,
                 num_beams: int   = 120,
                 max_range: float = 5.0,
                 noise_std: float = 0.02):
        self.num_beams = num_beams
        self.max_range = max_range
        self.noise_std = noise_std
        self.angles    = np.linspace(-np.pi, np.pi, num_beams, endpoint=False)

    # ── Main API ──────────────────────────────────────────────────────────

    def scan(self, robot, env) -> np.ndarray:
        """
        Vectorised LiDAR scan — all beams in one numpy call.

        Strategy: sample every (step) metres along every beam simultaneously.
        Shape (N_steps, N_beams) → look up obstacle_map → find first hit.
        """
        beam_angles = robot.theta + self.angles          # (B,)
        cos_a       = np.cos(beam_angles)
        sin_a       = np.sin(beam_angles)

        step    = env.resolution / 2.0
        n_steps = int(self.max_range / step) + 1
        r_vals  = np.arange(1, n_steps) * step           # (N,)

        # World coords for all (step, beam) combos  →  shape (N, B)
        xs = robot.x + r_vals[:, None] * cos_a[None, :]
        ys = robot.y + r_vals[:, None] * sin_a[None, :]

        # Grid indices
        gxs = np.clip((xs / env.resolution).astype(np.int32),
                      0, env.grid_width  - 1)
        gys = np.clip((ys / env.resolution).astype(np.int32),
                      0, env.grid_height - 1)

        # Obstacle or out-of-bounds
        oob = (xs < 0) | (xs >= env.width) | (ys < 0) | (ys >= env.height)
        hit = env.obstacle_map[gys, gxs] | oob           # (N, B) bool

        first_idx = np.argmax(hit, axis=0)               # (B,)
        any_hit   = hit.any(axis=0)                      # (B,)
        ranges    = np.where(any_hit, r_vals[first_idx], self.max_range)

        # Gaussian noise
        if self.noise_std > 0:
            ranges += np.random.normal(0.0, self.noise_std, self.num_beams)
            ranges  = np.clip(ranges, 0.0, self.max_range)

        return ranges

    # ── Helpers ───────────────────────────────────────────────────────────

    def hit_points_world(self, robot, ranges) -> tuple:
        """Return (hx, hy) world-coord arrays for beams that hit something."""
        beam_angles = robot.theta + self.angles
        hx   = robot.x + ranges * np.cos(beam_angles)
        hy   = robot.y + ranges * np.sin(beam_angles)
        mask = ranges < self.max_range - 0.05
        return hx[mask], hy[mask]

    def all_endpoints_world(self, robot, ranges) -> tuple:
        """Return ALL beam endpoint arrays (including max-range returns)."""
        beam_angles = robot.theta + self.angles
        return (robot.x + ranges * np.cos(beam_angles),
                robot.y + ranges * np.sin(beam_angles))
