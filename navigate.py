"""
navigate.py — Core navigation runner (used by run_experiment.py and main.py)

Runs ONE full navigation trial on a given environment and returns metrics.
Optionally renders a video.

This is the simulation engine, decoupled from argument parsing so it can
be called programmatically from run_experiment.py or stand-alone from main.py.
"""

import time, os
import numpy as np
import subprocess

from environment    import Environment, START, GOAL
from robot          import Robot
from lidar_sensor   import LidarSensor
from occupancy_grid import OccupancyGrid
from a_star         import AStarPlanner
from dwa_planner    import DWAPlanner

DT              = 0.1
GOAL_THRESHOLD  = 0.5
REPLAN_INTERVAL = 20
PLAN_INFLATION  = 0.22
LOOKAHEAD_DIST  = 1.0
MAX_STEPS       = 5000


def run_navigation(env,
                   seed=0,
                   render_video=False,
                   frame_dir=None,
                   output_mp4=None,
                   fps=20,
                   frame_every=3,
                   verbose=True):
    """
    Run one navigation trial.

    Parameters
    ----------
    env           : Environment instance
    seed          : random seed for LiDAR noise
    render_video  : if True, capture frames and encode MP4
    frame_dir     : directory to save PNG frames (required if render_video)
    output_mp4    : path for output .mp4 (required if render_video)
    fps           : video frame rate
    frame_every   : capture 1 frame every N simulation steps
    verbose       : print progress to console

    Returns
    -------
    dict with keys: ok, steps, sim_time, path_length, efficiency,
                    collisions, wall_time, video_path
    """
    np.random.seed(seed)

    robot = Robot(*START)
    lidar = LidarSensor(90, 5.0, 0.01)
    occ   = OccupancyGrid(env)
    pa    = AStarPlanner(env)
    dwa   = DWAPlanner(robot, alpha=2.0, beta=0.3, gamma=1.0)
    pm    = env.inflate(PLAN_INFLATION)

    # Video renderer (lazy import — only needed when rendering)
    renderer = None
    if render_video:
        from make_video import VideoRenderer
        os.makedirs(frame_dir, exist_ok=True)
        renderer = VideoRenderer(env, START, GOAL,
                                 frame_dir=frame_dir)

    global_path = None
    coll = 0; plen = 0.0; prev = START; ok = False
    t0 = time.time()

    for step in range(1, MAX_STEPS + 1):
        ranges = lidar.scan(robot, env)
        occ.update(robot, lidar, ranges)

        if global_path is None or step % REPLAN_INTERVAL == 0:
            gp = pa.plan((robot.x, robot.y), GOAL, pm)
            if gp is None:
                gp = pa.plan((robot.x, robot.y), GOAL, env.obstacle_map)
            if gp is None:
                robot.update(0, 0.5, DT); continue
            global_path = gp

        wp = GOAL
        for pt in global_path:
            if np.hypot(pt[0]-robot.x, pt[1]-robot.y) >= LOOKAHEAD_DIST:
                wp = pt; break

        v, w = dwa.plan(robot, wp, ranges, lidar, env=env)
        robot.update(v, w, DT)

        if env.is_obstacle(robot.x, robot.y):
            coll += 1
            robot.update(-0.5, 0.9, DT * 6)
            global_path = None; dwa._stuck_count = 0

        dx = robot.x-prev[0]; dy = robot.y-prev[1]
        plen += np.hypot(dx, dy); prev = (robot.x, robot.y)

        if renderer and step % frame_every == 0:
            renderer.capture(step, robot, occ, global_path, ranges, lidar, v, w)

        dist = np.hypot(robot.x-GOAL[0], robot.y-GOAL[1])

        if verbose and step % 100 == 0:
            print(f"    [{step:4d}] pos=({robot.x:.1f},{robot.y:.1f})"
                  f"  dist={dist:.1f}m  v={v:.2f}  coll={coll}")

        if dist < GOAL_THRESHOLD:
            ok = True
            if renderer:
                for _ in range(15):
                    renderer.capture(step, robot, occ,
                                     global_path, ranges, lidar, 0, 0)
            break

    wall = time.time() - t0
    straight = np.hypot(GOAL[0]-START[0], GOAL[1]-START[1])
    eff = straight / plen if plen > 0 else 0.0

    video_path = None
    if render_video and renderer and renderer.frame_id > 0:
        os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)
        cmd = ['ffmpeg', '-y', '-r', str(fps),
               '-i', f'{frame_dir}/frame_%05d.png',
               '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
               '-pix_fmt', 'yuv420p',
               '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
               output_mp4]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            video_path = output_mp4
        else:
            print(f"    ffmpeg error: {result.stderr[-300:]}")

    return dict(ok=ok, steps=step, sim_time=step*DT,
                path_length=plen, efficiency=eff,
                collisions=coll, wall_time=wall,
                video_path=video_path)
