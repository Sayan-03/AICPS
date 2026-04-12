"""
robot.py — Differential Drive Robot Model (Clearpath Jackal approximation)

State: (x, y, theta)
Control inputs: linear velocity v, angular velocity w
"""

import numpy as np


class Robot:
    def __init__(self, x: float, y: float, theta: float = 0.0):
        # Pose
        self.x = x
        self.y = y
        self.theta = theta  # heading in radians

        # Current velocities
        self.v = 0.0   # linear  (m/s)
        self.w = 0.0   # angular (rad/s)

        # Physical parameters (Jackal-like)
        self.radius     = 0.3    # collision radius (m)
        self.max_v      = 2.0    # max linear vel (m/s)
        self.min_v      = 0.0    # min linear vel (m/s)
        self.max_w      = 1.5    # max angular vel (rad/s)
        self.max_acc_v  = 1.0    # max linear acceleration (m/s²)
        self.max_acc_w  = 2.0    # max angular acceleration (rad/s²)

    # ── Kinematics ─────────────────────────────────────────────────────────

    def update(self, v: float, w: float, dt: float) -> None:
        """Integrate unicycle model forward by dt seconds."""
        self.v = np.clip(v, self.min_v, self.max_v)
        self.w = np.clip(w, -self.max_w, self.max_w)

        self.x     += self.v * np.cos(self.theta) * dt
        self.y     += self.v * np.sin(self.theta) * dt
        self.theta  = self._normalize(self.theta + self.w * dt)

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(angle: float) -> float:
        """Wrap angle to [-pi, pi]."""
        return (angle + np.pi) % (2 * np.pi) - np.pi

    @property
    def pose(self):
        return (self.x, self.y, self.theta)

    @property
    def position(self):
        return (self.x, self.y)

    def __repr__(self):
        return (f"Robot(x={self.x:.2f}, y={self.y:.2f}, "
                f"θ={np.degrees(self.theta):.1f}°, v={self.v:.2f})")
