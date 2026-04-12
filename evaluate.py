"""
evaluate.py — Batch Evaluation & Metrics Collection (Team 12 AICPS)

Runs the navigation simulation N times with different random seeds and
reports aggregate metrics for the project report:
  - Success rate
  - Average simulated time to goal
  - Average path length
  - Average path efficiency  (straight_line / actual_length)
  - Average collisions

Usage:
  python evaluate.py --runs 5
"""

import argparse
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from environment    import Environment
from robot          import Robot
from lidar_sensor   import LidarSensor
from occupancy_grid import OccupancyGrid
from a_star         import AStarPlanner
from dwa_planner    import DWAPlanner

START     = (1.5,  1.5)
GOAL      = (18.0, 18.0)
DT        = 0.1
MAX_STEPS = 5000
PLAN_INF  = 0.22
LOOKAHEAD = 1.0
STRAIGHT  = np.hypot(GOAL[0]-START[0], GOAL[1]-START[1])


def run_once(seed):
    np.random.seed(seed)
    env   = Environment.make_cluttered()
    robot = Robot(*START)
    lidar = LidarSensor(90, 5.0, 0.01)
    occ   = OccupancyGrid(env)
    pa    = AStarPlanner(env)
    dwa   = DWAPlanner(robot, alpha=2.0, beta=0.3, gamma=1.0)
    pm    = env.inflate(PLAN_INF)

    global_path = None; coll = 0; plen = 0.0; prev = START; ok = False
    for step in range(1, MAX_STEPS + 1):
        ranges = lidar.scan(robot, env)
        occ.update(robot, lidar, ranges)
        if global_path is None or step % 20 == 0:
            gp = pa.plan((robot.x, robot.y), GOAL, pm)
            if gp is None: gp = pa.plan((robot.x, robot.y), GOAL, env.obstacle_map)
            if gp is None: robot.update(0, 0.5, DT); continue
            global_path = gp
        wp = GOAL
        for pt in global_path:
            if np.hypot(pt[0]-robot.x, pt[1]-robot.y) >= LOOKAHEAD: wp = pt; break
        v, w = dwa.plan(robot, wp, ranges, lidar, env=env)
        robot.update(v, w, DT)
        if env.is_obstacle(robot.x, robot.y):
            coll += 1; robot.update(-0.5, 0.9, DT*6); global_path = None; dwa._stuck_count = 0
        dx=robot.x-prev[0]; dy=robot.y-prev[1]; plen+=np.hypot(dx,dy); prev=(robot.x,robot.y)
        if np.hypot(robot.x-GOAL[0], robot.y-GOAL[1]) < 0.5:
            ok = True; break
    eff = STRAIGHT / plen if plen > 0 else 0.0
    return dict(seed=seed, ok=ok, steps=step, sim_time=step*DT,
                path_length=plen, efficiency=eff, collisions=coll)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', type=int, default=5)
    args = p.parse_args()

    print(f"\nRunning {args.runs} evaluation episodes …\n")
    results = []
    for i in range(args.runs):
        t0 = time.time()
        r  = run_once(seed=i*13+1)
        dt = time.time()-t0
        st = "✅" if r['ok'] else "❌"
        print(f"  Run {i+1:2d}  {st}  steps={r['steps']:4d}  "
              f"sim={r['sim_time']:5.1f}s  path={r['path_length']:5.1f}m  "
              f"eff={r['efficiency']:.2f}  coll={r['collisions']}  "
              f"(wall {dt:.1f}s)")
        results.append(r)

    succ = [r for r in results if r['ok']]
    rate = len(succ)/len(results)*100

    print("\n" + "="*58)
    print(f"  Runs            : {args.runs}")
    print(f"  Success rate    : {rate:.0f}%  ({len(succ)}/{args.runs})")
    if succ:
        print(f"  Avg sim time    : {np.mean([r['sim_time']    for r in succ]):.1f} s")
        print(f"  Avg path length : {np.mean([r['path_length'] for r in succ]):.1f} m")
        print(f"  Avg efficiency  : {np.mean([r['efficiency']  for r in succ]):.2f}")
    print(f"  Avg collisions  : {np.mean([r['collisions']  for r in results]):.1f}")
    print("="*58)

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.patch.set_facecolor('#1a1a2e')
    keys   = ['sim_time', 'path_length', 'efficiency']
    labels = ['Sim time (s)', 'Path length (m)', 'Efficiency']
    colors = ['#4ecdc4', '#ffd93d', '#06d6a0']
    for ax, key, label, color in zip(axes, keys, labels, colors):
        vals = [r[key] for r in results]
        bars = ax.bar([f"R{r['seed']}" for r in results], vals,
                      color=color, edgecolor='#333', width=0.6)
        for bar, res in zip(bars, results):
            if not res['ok']:
                bar.set_hatch('//'); bar.set_edgecolor('red')
        ax.set_title(label, color='white', fontsize=10)
        ax.set_facecolor('#16213e'); ax.tick_params(colors='white')
        for sp in ax.spines.values(): sp.set_edgecolor('#444')
    plt.suptitle('Evaluation Results  (hatched = goal not reached)',
                 color='white', fontsize=11)
    plt.tight_layout()
    out = '/tmp/evaluation_results.png'
    plt.savefig(out, dpi=100, facecolor=fig.get_facecolor())
    print(f"\nChart saved → {out}")


if __name__ == '__main__':
    main()
