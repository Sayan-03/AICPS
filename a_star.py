"""
a_star.py — A* Global Path Planner

Operates on a 2-D boolean obstacle map (True = obstacle).
Supports 8-directional movement with diagonal cost = √2.
Returns a list of (x, y) world-coordinate waypoints.
"""

import heapq
import numpy as np


class AStarPlanner:
    def __init__(self, env):
        self.env = env

    # ── Public API ─────────────────────────────────────────────────────────

    def plan(self, start_world: tuple, goal_world: tuple,
             obstacle_map: np.ndarray) -> list | None:
        """
        Compute shortest collision-free path.

        Parameters
        ----------
        start_world   : (x, y) start position in world coords (metres)
        goal_world    : (x, y) goal  position in world coords (metres)
        obstacle_map  : (H, W) bool array; True = obstacle / inflated cell

        Returns
        -------
        list of (x, y) world-coord waypoints from start → goal,
        or None if no path exists.
        """
        sx, sy = self.env.world_to_grid(*start_world)
        gx, gy = self.env.world_to_grid(*goal_world)

        # If goal cell is blocked, find nearest free cell
        if self._blocked(gx, gy, obstacle_map):
            result = self._nearest_free(gx, gy, obstacle_map)
            if result is None:
                return None
            gx, gy = result

        # ── A* search ─────────────────────────────────────────────────────
        DIRS   = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
        COSTS  = [1.0,  1.0,   1.0,  1.0,  1.414,1.414, 1.414, 1.414]
        H, W   = obstacle_map.shape

        open_heap = []
        heapq.heappush(open_heap, (0.0, (sx, sy)))
        came_from: dict = {}
        g_score = {(sx, sy): 0.0}

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == (gx, gy):
                return self._reconstruct(came_from, cur)

            cx, cy = cur
            for (dx, dy), cost in zip(DIRS, COSTS):
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < W and 0 <= ny < H):
                    continue
                if obstacle_map[ny, nx]:
                    continue
                new_g = g_score[cur] + cost
                nb    = (nx, ny)
                if new_g < g_score.get(nb, float('inf')):
                    came_from[nb] = cur
                    g_score[nb]   = new_g
                    f = new_g + self._h(nx, ny, gx, gy)
                    heapq.heappush(open_heap, (f, nb))

        return None  # unreachable

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _h(x: int, y: int, gx: int, gy: int) -> float:
        """Euclidean heuristic (admissible for 8-directional movement)."""
        return np.hypot(x - gx, y - gy)

    def _reconstruct(self, came_from: dict, node: tuple) -> list:
        """Walk back through came_from and convert grid → world coords."""
        path = []
        while node in came_from:
            path.append(node)
            node = came_from[node]
        path.append(node)          # append start
        path.reverse()
        return [self.env.grid_to_world(gx, gy) for (gx, gy) in path]

    @staticmethod
    def _blocked(gx: int, gy: int, omap: np.ndarray) -> bool:
        H, W = omap.shape
        if not (0 <= gx < W and 0 <= gy < H):
            return True
        return bool(omap[gy, gx])

    @staticmethod
    def _nearest_free(gx: int, gy: int, omap: np.ndarray):
        """BFS outward from (gx, gy) to find the nearest free cell."""
        H, W = omap.shape
        from collections import deque
        visited = set()
        q = deque()
        q.append((gx, gy))
        visited.add((gx, gy))
        while q:
            cx, cy = q.popleft()
            if not omap[cy, cx]:
                return cx, cy
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx, ny = cx+dx, cy+dy
                if (0 <= nx < W and 0 <= ny < H and
                        (nx, ny) not in visited):
                    visited.add((nx, ny))
                    q.append((nx, ny))
        return None
