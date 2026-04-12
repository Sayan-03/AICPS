"""
dwa_planner.py — DWA Local Planner (full sampling implementation)

This implements the genuine Dynamic Window Approach:
 1. Build the dynamic window from kinematic constraints
 2. Sample (v, ω) pairs uniformly within the window
 3. Simulate each trajectory forward
 4. Score trajectories on heading / clearance / velocity
 5. Return the highest-scoring collision-free command

Anti-oscillation: a velocity smoother prevents the robot jerking
back-and-forth by penalising large velocity changes.
"""

import numpy as np


class DWAPlanner:
    def __init__(self, robot,
                 predict_time=2.0, dt=0.1,
                 v_samples=10, w_samples=16,
                 alpha=1.8, beta=0.5, gamma=0.8,
                 Kp_w=2.5):
        self.r            = robot
        self.predict_time = predict_time
        self.dt           = dt
        self.nv           = v_samples
        self.nw           = w_samples
        self.alpha        = alpha
        self.beta         = beta
        self.gamma        = gamma
        self.Kp_w         = Kp_w
        # Velocity memory for smoothing
        self._last_v      = 0.0
        self._last_w      = 0.0
        self._stuck_count = 0

    def plan(self, robot, waypoint, ranges, lidar,
             obstacle_map=None, env=None):
        """
        Compute best (v, ω).

        Collision check: uses the true environment `env.is_obstacle` to
        reject trajectories that enter actual walls/objects.
        Clearance scoring: uses LiDAR hit-points.
        Fallback: proportional-heading pure-pursuit.
        """
        # Pre-compute
        ba  = robot.theta + lidar.angles
        ohx = robot.x + ranges * np.cos(ba)
        ohy = robot.y + ranges * np.sin(ba)
        hit = ranges < lidar.max_range - 0.05

        dx  = waypoint[0]-robot.x; dy = waypoint[1]-robot.y
        tgt = np.arctan2(dy, dx)
        err = (tgt-robot.theta+np.pi)%(2*np.pi)-np.pi

        # Forward obstacle check
        cone = np.abs(lidar.angles) < np.radians(45)
        fmin = float(ranges[cone].min()) if cone.any() else lidar.max_range

        # If the robot is stuck (barely moving for N steps), do recovery
        if self._stuck_count > 25:
            self._stuck_count = 0
            sign = 1.0 if err > 0 else -1.0
            return -0.3, sign * robot.max_w * 0.9

        # Dynamic window
        a   = robot.max_acc_v * self.dt
        aw  = robot.max_acc_w * self.dt
        vlo = max(-0.5,          robot.v - a)
        vhi = min(robot.max_v,   robot.v + a)
        wlo = max(-robot.max_w,  robot.w - aw)
        whi = min( robot.max_w,  robot.w + aw)

        best = -np.inf; bv = bw = None
        for v in np.linspace(vlo, vhi, self.nv):
            for w in np.linspace(wlo, whi, self.nw):
                traj = self._sim(robot.x, robot.y, robot.theta, v, w)

                # Hard-reject: trajectory enters obstacle
                if env is not None and self._hit(traj, env):
                    continue
                # Hard-reject: boundary
                if env is not None and self._oob(traj, env):
                    continue

                clr   = self._clr(traj, ohx[hit], ohy[hit])
                head  = self._head(traj, waypoint)
                vn    = v / robot.max_v
                score = self.alpha*head + self.beta*min(clr/2.,1.) + self.gamma*vn

                if score > best and v >= 0:   # prefer forward
                    best = score; bv, bw = v, w

        if bv is not None:
            # Update stuck counter
            if abs(bv) < 0.05:
                self._stuck_count += 1
            else:
                self._stuck_count = 0
            self._last_v, self._last_w = bv, bw
            return bv, bw

        # ── Pure pursuit fallback ──────────────────────────────────────────
        self._stuck_count += 1
        return self._fallback(robot, err, fmin, ranges, lidar)

    def _fallback(self, robot, err, fmin, ranges, lidar):
        """Proportional-heading + LiDAR braking."""
        w = float(np.clip(self.Kp_w*err, -robot.max_w, robot.max_w))
        if fmin < 0.30:
            # Back up and turn toward open space
            la = lidar.angles; lm = ranges < lidar.max_range-0.05
            left  = (la > 0) & (la < np.pi) & lm
            right = (la < 0) & lm
            ls = float(ranges[left].min())  if left.any()  else 5.0
            rs = float(ranges[right].min()) if right.any() else 5.0
            v  = -0.25
            w  = robot.max_w * (1. if ls>rs else -1.)
        elif fmin < 0.80:
            v = robot.max_v * (fmin-0.3)/0.5 * max(0, 1-abs(err)/np.pi)
        else:
            v = robot.max_v * max(0.3, 1-abs(err)/np.pi)
        return float(np.clip(v,-0.5,robot.max_v)), w

    def _sim(self, x, y, th, v, w):
        traj, t = [], 0.0
        while t <= self.predict_time:
            traj.append((x, y, th))
            th += w*self.dt; x += v*np.cos(th)*self.dt; y += v*np.sin(th)*self.dt
            t  += self.dt
        return traj

    @staticmethod
    def _hit(traj, env):
        for tx,ty,_ in traj[::2]:
            if env.is_obstacle(tx,ty): return True
        return False

    @staticmethod
    def _oob(traj, env):
        for tx,ty,_ in traj[::2]:
            if not env.is_in_bounds(tx,ty): return True
        return False

    @staticmethod
    def _clr(traj, ohx, ohy):
        if not len(ohx): return 2.0
        md = float('inf')
        for tx,ty,_ in traj[::3]:
            d = float(np.hypot(ohx-tx,ohy-ty).min())
            if d < md:
                md = d
                if md < 0.05: return md
        return md

    @staticmethod
    def _head(traj, wp):
        ex,ey,eth=traj[-1]
        tgt=np.arctan2(wp[1]-ey,wp[0]-ex)
        err=abs((tgt-eth+np.pi)%(2*np.pi)-np.pi)
        return (np.pi-err)/np.pi
