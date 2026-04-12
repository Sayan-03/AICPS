"""
main.py — Autonomous Navigation Simulation  (Team 12 AICPS Project)

Architecture mirrors the ROS node design from the project spec:
  ┌──────────────┐  ranges   ┌───────────────┐  probability map
  │ LidarSensor  │ ────────▶ │ OccupancyGrid │ ─────────────────▶ (display)
  └──────────────┘           └───────────────┘
         │
         └──────────────────────────────────────────────────────────────┐
  ┌──────────────┐  path     ┌───────────────┐  waypoint  ┌──────────┐ │
  │ AStarPlanner │ ────────▶ │  DWAPlanner   │ ─────────▶ │  Robot   │ │
  └──────────────┘           └───────────────┘            └──────────┘ │
         ▲                                                      │       │
         └──────────────── environment map ────────────────────-┘       │
                                                          LiDAR ranges ─┘

Usage
─────
  python main.py                    # interactive window (Windows/Mac)
  python main.py --no-viz           # fastest, console output only
  python main.py --headless         # saves PNG frames (GPU server)

  # Make video from saved frames (needs ffmpeg on the server):
  ffmpeg -r 15 -i /tmp/nav_frames/frame_%05d.png -c:v libx264 nav.mp4
"""

import argparse
import time
import numpy as np

# ── Verified navigation parameters ───────────────────────────────────────────
START           = (1.5,  1.5)
GOAL            = (18.0, 18.0)
DT              = 0.1        # simulation time step (seconds)
GOAL_THRESHOLD  = 0.5        # metres — robot considered "at goal"
REPLAN_INTERVAL = 20         # A* replanning frequency (steps)
PLAN_INFLATION  = 0.22       # obstacle inflation for A* planning (m)
LOOKAHEAD_DIST  = 1.0        # path lookahead distance (m)
MAX_STEPS       = 5000
VIZ_INTERVAL    = 4          # render every N steps
LIDAR_NOISE     = 0.01       # LiDAR std-dev noise (m)
# ─────────────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description='Autonomous Robot Navigation — Team 12')
    p.add_argument('--headless',    action='store_true', help='Save PNG frames')
    p.add_argument('--save-frames', action='store_true', help='Save PNG frames')
    p.add_argument('--no-viz',      action='store_true', help='No display (fastest)')
    return p.parse_args()


def main():
    args = parse_args()
    if args.headless or args.no_viz:
        import matplotlib
        matplotlib.use('Agg')

    from environment    import Environment
    from robot          import Robot
    from lidar_sensor   import LidarSensor
    from occupancy_grid import OccupancyGrid
    from a_star         import AStarPlanner
    from dwa_planner    import DWAPlanner
    from visualizer     import Visualizer

    print("=" * 60)
    print("  Autonomous Navigation Simulation — Team 12 AICPS")
    print("=" * 60)

    # ── Initialise modules ────────────────────────────────────────────────
    env   = Environment.make_cluttered()
    robot = Robot(*START)
    lidar = LidarSensor(num_beams=90, max_range=5.0, noise_std=LIDAR_NOISE)
    occ   = OccupancyGrid(env)
    pa    = AStarPlanner(env)
    dwa   = DWAPlanner(robot, alpha=2.0, beta=0.3, gamma=1.0)

    # Pre-compute planning map (inflated true obstacle map)
    plan_map = env.inflate(PLAN_INFLATION)

    viz = None
    if not args.no_viz:
        viz = Visualizer(env, START, GOAL,
                         headless=(args.headless or args.save_frames))

    if not args.no_viz:
        import matplotlib.pyplot as plt
        plt.ion()

    # ── Metrics tracking ──────────────────────────────────────────────────
    metrics = dict(collisions=0, path_length=0.0, prev_pos=START)
    global_path = None
    goal_reached = False
    wall_t0 = time.time()

    print(f"  Start : {START}")
    print(f"  Goal  : {GOAL}")
    print(f"  Map   : 20×20 m,  resolution 0.2 m/cell")
    print("-" * 60)

    for step in range(1, MAX_STEPS + 1):

        # ── 1. LiDAR scan (Perception Module) ────────────────────────────
        ranges = lidar.scan(robot, env)

        # ── 2. Update occupancy grid (Mapping) ────────────────────────────
        occ.update(robot, lidar, ranges)

        # ── 3. Global path planning (A*) ──────────────────────────────────
        if global_path is None or step % REPLAN_INTERVAL == 0:
            gp = pa.plan((robot.x, robot.y), GOAL, plan_map)
            if gp is None:                            # fallback: bare map
                gp = pa.plan((robot.x, robot.y), GOAL, env.obstacle_map)
            if gp is None:
                robot.update(0.0, 0.5, DT)
                continue
            global_path = gp

        # ── 4. Pick lookahead waypoint ────────────────────────────────────
        wp = GOAL
        for pt in global_path:
            if np.hypot(pt[0]-robot.x, pt[1]-robot.y) >= LOOKAHEAD_DIST:
                wp = pt
                break

        # ── 5. DWA local planning ─────────────────────────────────────────
        v, w = dwa.plan(robot, wp, ranges, lidar, env=env)

        # ── 6. Apply velocity command (Control Module) ────────────────────
        robot.update(v, w, DT)

        # ── 7. Collision detection & recovery ─────────────────────────────
        if env.is_obstacle(robot.x, robot.y):
            metrics['collisions'] += 1
            print(f"  [{step:4d}] 💥 Collision at ({robot.x:.2f},{robot.y:.2f})")
            robot.update(-0.5, 0.9, DT * 6)
            global_path = None
            dwa._stuck_count = 0

        # ── 8. Path length ────────────────────────────────────────────────
        dx = robot.x - metrics['prev_pos'][0]
        dy = robot.y - metrics['prev_pos'][1]
        metrics['path_length'] += np.hypot(dx, dy)
        metrics['prev_pos'] = (robot.x, robot.y)

        # ── 9. Goal check ─────────────────────────────────────────────────
        dist = np.hypot(robot.x - GOAL[0], robot.y - GOAL[1])
        if dist < GOAL_THRESHOLD:
            robot.update(0, 0, DT)
            goal_reached = True
            if viz:
                viz.update(robot, occ, global_path, ranges, lidar)
            break

        # ── 10. Visualise ─────────────────────────────────────────────────
        if viz and step % VIZ_INTERVAL == 0:
            viz.update(robot, occ, global_path, ranges, lidar)

        # ── 11. Console progress ──────────────────────────────────────────
        if step % 100 == 0:
            print(f"  [{step:4d}] pos=({robot.x:.1f},{robot.y:.1f})  "
                  f"dist={dist:.1f}m  v={v:.2f}m/s  ω={w:.2f}rad/s  "
                  f"coll={metrics['collisions']}")

    # ── Final report ──────────────────────────────────────────────────────
    wall = time.time() - wall_t0
    straight = np.hypot(GOAL[0]-START[0], GOAL[1]-START[1])

    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print("  ✅  GOAL REACHED!" if goal_reached else "  ❌  Did not reach goal.")
    print(f"  Steps          : {step}")
    print(f"  Simulated time : {step*DT:.1f} s")
    print(f"  Wall-clock     : {wall:.1f} s")
    print(f"  Path length    : {metrics['path_length']:.2f} m")
    print(f"  Straight-line  : {straight:.2f} m")
    if metrics['path_length'] > 0:
        print(f"  Path efficiency: {straight/metrics['path_length']:.2f}  (1.0 = optimal)")
    print(f"  Collisions     : {metrics['collisions']}")
    print("=" * 60)

    if viz:
        viz.show_final()


if __name__ == '__main__':
    main()
