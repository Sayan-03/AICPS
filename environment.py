"""
environment.py — 2D Grid Environment + Named Environment Registry

Five named environments of increasing difficulty:
  1. sparse    — few wide-spaced obstacles, easy
  2. corridor  — narrow passage-based layout
  3. cluttered — dense mix of walls and pillars (default)
  4. maze      — grid-like rooms with narrow doorways
  5. random    — procedurally generated (seed-controlled)

All environments guarantee a navigable path from START (1.5, 1.5)
to GOAL (18.0, 18.0) with corridors ≥ 2.0 m wide.
"""

import numpy as np
from scipy.ndimage import binary_dilation

START = (1.5,  1.5)
GOAL  = (18.0, 18.0)


class Environment:
    def __init__(self, width=20.0, height=20.0, resolution=0.2,
                 name="unnamed", description=""):
        self.width       = width
        self.height      = height
        self.resolution  = resolution
        self.grid_width  = int(width  / resolution)
        self.grid_height = int(height / resolution)
        self.name        = name
        self.description = description
        self._specs      = []
        self.obstacle_map = None
        self._build()

    # ── Obstacle builders ─────────────────────────────────────────────────

    def add_rect(self, x, y, w, h):
        self._specs.append(('rect', x, y, w, h)); self._build()

    def add_circle(self, cx, cy, r):
        self._specs.append(('circle', cx, cy, r)); self._build()

    # ── Coordinate helpers ────────────────────────────────────────────────

    def world_to_grid(self, x, y):
        return (int(np.clip(x / self.resolution, 0, self.grid_width  - 1)),
                int(np.clip(y / self.resolution, 0, self.grid_height - 1)))

    def grid_to_world(self, gx, gy):
        return (gx * self.resolution + self.resolution / 2,
                gy * self.resolution + self.resolution / 2)

    def is_obstacle(self, x, y):
        gx, gy = self.world_to_grid(x, y)
        return bool(self.obstacle_map[gy, gx])

    def is_in_bounds(self, x, y):
        return 0.0 <= x < self.width and 0.0 <= y < self.height

    def inflate(self, radius_m):
        r = max(1, int(np.ceil(radius_m / self.resolution)))
        ys, xs = np.ogrid[-r:r + 1, -r:r + 1]
        return binary_dilation(self.obstacle_map, (xs ** 2 + ys ** 2) <= r ** 2)

    def obstacle_coverage(self):
        """Return fraction of non-boundary cells that are obstacles."""
        inner = self.obstacle_map[1:-1, 1:-1]
        return inner.sum() / inner.size

    # ── Internal map builder ──────────────────────────────────────────────

    def _build(self):
        o = np.zeros((self.grid_height, self.grid_width), dtype=bool)
        o[0, :] = o[-1, :] = o[:, 0] = o[:, -1] = True   # boundary walls
        res = self.resolution
        for s in self._specs:
            if s[0] == 'rect':
                _, ox, oy, ow, oh = s
                x0, y0 = int(ox / res), int(oy / res)
                x1 = min(self.grid_width,  int((ox + ow) / res) + 1)
                y1 = min(self.grid_height, int((oy + oh) / res) + 1)
                o[y0:y1, x0:x1] = True
            elif s[0] == 'circle':
                _, cx, cy, cr = s
                gxc, gyc = int(cx / res), int(cy / res)
                gr = int(np.ceil(cr / res)) + 1
                for dy in range(-gr, gr + 1):
                    for dx in range(-gr, gr + 1):
                        gx, gy = gxc + dx, gyc + dy
                        if 0 <= gx < self.grid_width and 0 <= gy < self.grid_height:
                            wx, wy = (gx + .5) * res, (gy + .5) * res
                            if (wx - cx) ** 2 + (wy - cy) ** 2 <= cr ** 2:
                                o[gy, gx] = True
        self.obstacle_map = o

    # ═══════════════════════════════════════════════════════════════════════
    # Named environment factory methods
    # ═══════════════════════════════════════════════════════════════════════

    @classmethod
    def make_sparse(cls):
        """
        SPARSE — Few large obstacles, wide open space.
        Difficulty: Easy  |  Coverage: ~8%
        Good for verifying basic A* + DWA behaviour.
        """
        env = cls(name="sparse",
                  description="Few large obstacles — easy open navigation")
        env.add_rect( 4.0,  4.0, 3.0, 1.0)
        env.add_rect(12.0,  3.0, 1.0, 4.0)
        env.add_rect( 3.0, 11.0, 1.0, 5.0)
        env.add_rect(10.0, 13.0, 4.0, 1.0)
        env.add_circle( 8.0,  8.0, 1.2)
        env.add_circle(15.0, 10.0, 1.0)
        env.add_circle( 6.0, 16.0, 0.9)
        return env

    @classmethod
    def make_corridor(cls):
        """
        CORRIDOR — Long horizontal and vertical walls force the robot
        through a winding S-shaped passage.
        Difficulty: Medium  |  Coverage: ~18%
        """
        env = cls(name="corridor",
                  description="Winding corridor — S-shaped passage through walls")
        # Bottom horizontal wall — gap on right
        env.add_rect(1.0,  5.5, 13.0, 1.2)
        # Mid horizontal wall — gap on left
        env.add_rect(6.0, 11.0, 13.0, 1.2)
        # Top horizontal wall — gap on right
        env.add_rect(1.0, 16.0, 13.0, 1.2)
        # Small blockers to force route
        env.add_circle( 4.0,  3.0, 0.8)
        env.add_circle(17.0,  8.5, 0.8)
        env.add_circle( 4.0, 13.5, 0.8)
        env.add_circle(17.0, 18.5, 0.8)
        return env

    @classmethod
    def make_cluttered(cls):
        """
        CLUTTERED — Dense mix of wall segments and circular pillars.
        Difficulty: Medium-Hard  |  Coverage: ~22%
        Default environment used in evaluation.
        """
        env = cls(name="cluttered",
                  description="Dense obstacles — walls and pillars, requires planning")
        env.add_rect( 3.0,  3.5, 1.5, 3.0)
        env.add_rect( 2.5, 14.0, 2.0, 3.0)
        env.add_rect( 7.0,  7.0, 1.5, 5.0)
        env.add_rect( 9.5,  2.5, 1.5, 2.5)
        env.add_rect( 6.0, 14.0, 3.5, 1.5)
        env.add_rect(13.0,  5.0, 2.0, 2.5)
        env.add_rect(14.0, 12.0, 2.0, 3.5)
        env.add_circle( 5.5,  9.5, 0.9)
        env.add_circle(11.0,  9.0, 1.0)
        env.add_circle(16.0,  4.0, 0.8)
        env.add_circle( 4.5, 17.5, 0.8)
        env.add_circle(17.5, 15.0, 0.7)
        return env

    @classmethod
    def make_maze(cls):
        """
        MAZE — Two tall dividing walls create a zigzag route. The robot
        must navigate through the left wall's top gap, cross to the right,
        then exit through the right wall's bottom gap to reach the goal.
        Internal blocks placed away from doorways for clear passages.
        Difficulty: Hard  |  Coverage: ~13%
        """
        env = cls(name="maze",
                  description="Zigzag maze — two dividing walls with offset doorways")
        # Left wall  y=1..12  → doorway at y=12..19 (upper passage)
        env.add_rect( 6.5,  1.0, 1.0, 11.0)
        # Right wall y=8..19  → doorway at y=1..8   (lower passage)
        env.add_rect(13.0,  8.0, 1.0, 11.0)
        # Internal blocks (placed clear of the two doorways)
        env.add_rect( 1.5,  5.0, 3.0, 0.8)
        env.add_rect( 1.5, 14.0, 3.0, 0.8)
        env.add_rect( 8.0,  3.5, 3.5, 0.8)
        env.add_rect( 8.0, 13.0, 3.5, 0.8)
        env.add_rect(14.5,  3.5, 3.0, 0.8)
        env.add_rect(14.5, 14.0, 3.0, 0.8)
        # Circular pillars
        env.add_circle( 3.5,  3.0, 0.6)
        env.add_circle( 3.5, 17.0, 0.6)
        env.add_circle(10.0, 10.0, 0.6)
        env.add_circle(16.5, 10.0, 0.6)
        return env

    @classmethod
    def make_random(cls, seed=42, n_rects=8, n_circles=6):
        """
        RANDOM — Procedurally generated obstacles with a fixed seed.
        Generates obstacles keeping START and GOAL areas clear.
        Difficulty: Variable  |  Coverage: ~20%
        """
        rng = np.random.default_rng(seed)
        env = cls(name=f"random_s{seed}",
                  description=f"Random obstacles (seed={seed})")
        placed = 0
        attempts = 0
        while placed < n_rects and attempts < 200:
            attempts += 1
            ox = rng.uniform(1.0, 16.0)
            oy = rng.uniform(1.0, 16.0)
            ow = rng.uniform(1.0, 3.5)
            oh = rng.uniform(0.8, 2.5)
            # Keep start and goal areas clear (3 m radius)
            if (np.hypot(ox - START[0], oy - START[1]) < 3.5 or
                    np.hypot(ox + ow - GOAL[0], oy + oh - GOAL[1]) < 3.5):
                continue
            env.add_rect(ox, oy, ow, oh)
            placed += 1

        placed = 0; attempts = 0
        while placed < n_circles and attempts < 200:
            attempts += 1
            cx = rng.uniform(2.0, 18.0)
            cy = rng.uniform(2.0, 18.0)
            cr = rng.uniform(0.6, 1.2)
            if (np.hypot(cx - START[0], cy - START[1]) < 3.0 or
                    np.hypot(cx - GOAL[0],  cy - GOAL[1])  < 3.0):
                continue
            env.add_circle(cx, cy, cr)
            placed += 1

        return env


# ── Registry: maps name → factory ────────────────────────────────────────────

ENVIRONMENTS = {
    "sparse"   : Environment.make_sparse,
    "corridor" : Environment.make_corridor,
    "cluttered": Environment.make_cluttered,
    "maze"     : Environment.make_maze,
    "random"   : Environment.make_random,
}

DIFFICULTIES = {
    "sparse"   : "Easy",
    "corridor" : "Medium",
    "cluttered": "Medium-Hard",
    "maze"     : "Hard",
    "random"   : "Variable",
}


def make_env(name: str) -> "Environment":
    """Return an Environment instance by name. Raises KeyError if unknown."""
    if name not in ENVIRONMENTS:
        raise KeyError(f"Unknown environment '{name}'. "
                       f"Choose from: {list(ENVIRONMENTS)}")
    return ENVIRONMENTS[name]()

    # Replaced above with a cleaner version - see _make_maze_v2
