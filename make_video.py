"""
make_video.py — 4-Panel Simulation Video Renderer

Can be used in two ways:

  1. Stand-alone:
       python make_video.py                   # uses 'cluttered' env
       python make_video.py --env maze        # any named environment
       python make_video.py --env random --fps 30

  2. Programmatically (called by navigate.py / run_experiment.py):
       from make_video import VideoRenderer
       renderer = VideoRenderer(env, START, GOAL, frame_dir='/tmp/frames')
       renderer.capture(step, robot, occ, path, ranges, lidar, v, w)
"""

import argparse, os, subprocess, sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from environment    import ENVIRONMENTS, make_env, START, GOAL
from robot          import Robot
from lidar_sensor   import LidarSensor
from occupancy_grid import OccupancyGrid
from a_star         import AStarPlanner
from dwa_planner    import DWAPlanner

DT             = 0.1
PLAN_INFLATION = 0.22
LOOKAHEAD      = 1.0
REPLAN         = 20

OCC_CMAP = LinearSegmentedColormap.from_list(
    'occ', ['#06d6a0', '#2d2d44', '#ff6b6b'], N=256)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--env',      default='cluttered',
                   choices=list(ENVIRONMENTS),
                   help='Environment to run')
    p.add_argument('--steps',   type=int, default=5000)
    p.add_argument('--fps',     type=int, default=20)
    p.add_argument('--outdir',  default='results',
                   help='Base results directory')
    return p.parse_args()


class VideoRenderer:
    """Renders one 4-panel frame per call and saves it as PNG."""

    def __init__(self, env, start, goal, frame_dir='/tmp/nav_frames'):
        self.env      = env
        self.start    = start
        self.goal     = goal
        self.frame_dir= frame_dir
        self.trail    = []
        self.frame_id = 0
        self.ts_steps = []
        self.ts_v     = []
        self.ts_w     = []
        self.ts_dist  = []

        os.makedirs(frame_dir, exist_ok=True)

        self.fig = plt.figure(figsize=(16, 7.5), facecolor='#0d0d1a')
        gs = GridSpec(2, 3, figure=self.fig,
                      left=0.04, right=0.98, top=0.90, bottom=0.07,
                      wspace=0.28, hspace=0.35)
        self.ax_env  = self.fig.add_subplot(gs[:, 0])
        self.ax_map  = self.fig.add_subplot(gs[:, 1])
        self.ax_vel  = self.fig.add_subplot(gs[0, 2])
        self.ax_dist = self.fig.add_subplot(gs[1, 2])

        for ax in (self.ax_env, self.ax_map, self.ax_vel, self.ax_dist):
            ax.set_facecolor('#13132b')
            for sp in ax.spines.values(): sp.set_edgecolor('#333')
            ax.tick_params(colors='#888', labelsize=7)

    def capture(self, step, robot, occ, path, ranges, lidar, v, w):
        self.trail.append((robot.x, robot.y))
        self.ts_steps.append(step * DT)
        self.ts_v.append(v); self.ts_w.append(w)
        self.ts_dist.append(np.hypot(robot.x - self.goal[0],
                                      robot.y - self.goal[1]))

        self._draw_env(robot, path, ranges, lidar, step, v, w)
        self._draw_map(robot, occ)
        self._draw_vel()
        self._draw_dist()

        dist = self.ts_dist[-1]
        straight = np.hypot(self.goal[0]-self.start[0],
                             self.goal[1]-self.start[1])
        pct = max(0, 1 - dist / straight)
        env_label = getattr(self.env, 'name', 'env')
        self.fig.suptitle(
            f'Autonomous Navigation — {env_label.upper()}  │  '
            f't = {step*DT:5.1f} s  │  dist = {dist:.2f} m  │  '
            f'progress {pct*100:.0f}%',
            color='white', fontsize=11, y=0.97, fontfamily='monospace')

        self.fig.savefig(f'{self.frame_dir}/frame_{self.frame_id:05d}.png',
                         dpi=90, facecolor=self.fig.get_facecolor(),
                         bbox_inches='tight')
        self.frame_id += 1

    # ── Panels ────────────────────────────────────────────────────────────

    def _draw_env(self, robot, path, ranges, lidar, step, v, w):
        ax = self.ax_env
        ax.cla(); ax.set_facecolor('#13132b')
        ax.set_xlim(0, self.env.width); ax.set_ylim(0, self.env.height)
        ax.set_aspect('equal')
        ax.set_title('Environment & Navigation', color='#ccc', fontsize=9, pad=4)
        ax.set_xlabel('x (m)', color='#888', fontsize=7)
        ax.set_ylabel('y (m)', color='#888', fontsize=7)
        ax.tick_params(colors='#888', labelsize=6)

        ax.imshow(self.env.obstacle_map.astype(float), origin='lower',
                  extent=[0, self.env.width, 0, self.env.height],
                  cmap='Greys', vmin=0, vmax=1.4, alpha=0.75, zorder=1)

        ba = robot.theta + lidar.angles
        ex = robot.x + ranges * np.cos(ba)
        ey = robot.y + ranges * np.sin(ba)
        for i in range(0, len(ba), 6):
            ax.plot([robot.x, ex[i]], [robot.y, ey[i]],
                    color='#ff6b6b', lw=0.25, alpha=0.18, zorder=2)
        hit = ranges < lidar.max_range - 0.05
        if hit.any():
            ax.scatter(ex[hit], ey[hit], c='#ff6b6b', s=1.5,
                       alpha=0.55, zorder=3)

        if path and len(path) > 1:
            px = [p[0] for p in path]; py = [p[1] for p in path]
            ax.plot(px, py, '--', color='#4ecdc4', lw=1.2, alpha=0.7, zorder=4)
            ax.scatter(px[::5], py[::5], c='#4ecdc4', s=10, alpha=0.5, zorder=4)

        if len(self.trail) > 1:
            trail = np.array(self.trail)
            n = len(trail)
            for i in range(max(0, n - 200), n - 1):
                alpha = 0.15 + 0.55 * (i - max(0, n-200)) / min(n, 200)
                ax.plot(trail[i:i+2, 0], trail[i:i+2, 1],
                        color='#ffd93d', lw=1.0, alpha=alpha, zorder=5)

        ax.plot(*self.start, 'o', color='#06d6a0', ms=9, zorder=7)
        ax.annotate('START', self.start, fontsize=6, color='#06d6a0',
                    xytext=(self.start[0]+0.3, self.start[1]+0.3))
        ax.plot(*self.goal, '*', color='#ffd93d', ms=16, zorder=7)
        ax.annotate('GOAL', self.goal, fontsize=6, color='#ffd93d',
                    xytext=(self.goal[0]-1.2, self.goal[1]+0.3))

        circ = mpatches.Circle((robot.x, robot.y), robot.radius,
                                color='#1a1aff', ec='#4ecdc4', lw=2, zorder=8)
        ax.add_patch(circ)
        hdx = robot.radius * 1.8 * np.cos(robot.theta)
        hdy = robot.radius * 1.8 * np.sin(robot.theta)
        ax.annotate('', xy=(robot.x+hdx, robot.y+hdy),
                    xytext=(robot.x, robot.y),
                    arrowprops=dict(arrowstyle='->', color='#4ecdc4', lw=2),
                    zorder=9)
        ax.text(0.02, 0.98, f'v = {v:+.2f} m/s\nω = {w:+.2f} rad/s',
                transform=ax.transAxes, color='#ccc', fontsize=7, va='top',
                fontfamily='monospace',
                bbox=dict(fc='#0d0d1a', ec='#333', alpha=0.7, pad=3))

    def _draw_map(self, robot, occ):
        ax = self.ax_map
        ax.cla(); ax.set_facecolor('#13132b')
        ax.set_aspect('equal')
        ax.set_title('Occupancy Grid Map (built online)', color='#ccc',
                     fontsize=9, pad=4)
        ax.set_xlabel('x (m)', color='#888', fontsize=7)
        ax.set_ylabel('y (m)', color='#888', fontsize=7)
        ax.tick_params(colors='#888', labelsize=6)
        ax.imshow(occ.probability_map(), origin='lower',
                  extent=[0, self.env.width, 0, self.env.height],
                  cmap=OCC_CMAP, vmin=0, vmax=1, zorder=1)
        ax.plot(robot.x, robot.y, 'o', color='#4ecdc4', ms=6, zorder=3)
        ax.plot(*self.goal, '*', color='#ffd93d', ms=12, zorder=3)
        if len(self.trail) > 1:
            t = np.array(self.trail[-150:])
            ax.plot(t[:,0], t[:,1], '-', color='#ffd93d', lw=0.8, alpha=0.5)
        ax.text(0.01, 0.01, 'Red=Obstacle  Green=Free  Grey=Unknown',
                transform=ax.transAxes, color='#777', fontsize=5.5, va='bottom')

    def _draw_vel(self):
        ax = self.ax_vel
        ax.cla(); ax.set_facecolor('#13132b')
        ax.set_title('Velocity commands', color='#ccc', fontsize=8, pad=3)
        ax.set_xlabel('sim time (s)', color='#888', fontsize=6)
        ax.tick_params(colors='#888', labelsize=6)
        if len(self.ts_steps) < 2: return
        ts = self.ts_steps
        ax.plot(ts, self.ts_v, color='#4ecdc4', lw=1.0, label='v (m/s)')
        ax.plot(ts, self.ts_w, color='#ffd93d', lw=1.0, label='ω (rad/s)', alpha=0.8)
        ax.axhline(0, color='#444', lw=0.5)
        ax.set_ylim(-1.8, 2.2)
        ax.legend(fontsize=6, loc='upper left',
                  facecolor='#0d0d1a', labelcolor='white', framealpha=0.6)
        ax.set_xlim(max(0, ts[-1]-20), ts[-1]+0.5)
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    def _draw_dist(self):
        ax = self.ax_dist
        ax.cla(); ax.set_facecolor('#13132b')
        ax.set_title('Distance to goal', color='#ccc', fontsize=8, pad=3)
        ax.set_xlabel('sim time (s)', color='#888', fontsize=6)
        ax.set_ylabel('m', color='#888', fontsize=6)
        ax.tick_params(colors='#888', labelsize=6)
        if len(self.ts_steps) < 2: return
        ts, dist = self.ts_steps, self.ts_dist
        ax.fill_between(ts, dist, alpha=0.25, color='#ff6b6b')
        ax.plot(ts, dist, color='#ff6b6b', lw=1.2)
        ax.axhline(0.5, color='#06d6a0', lw=0.8, ls='--', label='goal threshold')
        ax.set_ylim(0, max(dist)*1.05+0.5)
        ax.legend(fontsize=6, loc='upper right',
                  facecolor='#0d0d1a', labelcolor='white', framealpha=0.6)
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    def close(self):
        plt.close(self.fig)


def main():
    args = parse_args()
    np.random.seed(0)

    env  = make_env(args.env)
    name = env.name

    outdir     = os.path.join(args.outdir, name)
    frame_dir  = os.path.join(outdir, 'nav_frames')
    output_mp4 = os.path.join(outdir, f'nav_{name}.mp4')
    os.makedirs(frame_dir, exist_ok=True)

    robot = Robot(*START)
    lidar = LidarSensor(90, 5.0, 0.01)
    occ   = OccupancyGrid(env)
    pa    = AStarPlanner(env)
    dwa   = DWAPlanner(robot, alpha=2.0, beta=0.3, gamma=1.0)
    pm    = env.inflate(PLAN_INFLATION)

    renderer    = VideoRenderer(env, START, GOAL, frame_dir=frame_dir)
    global_path = None
    coll = plen = 0; prev = START
    t0 = time.time()

    print(f"\nRendering [{name}] → {frame_dir} …")

    for step in range(1, args.steps + 1):
        ranges = lidar.scan(robot, env)
        occ.update(robot, lidar, ranges)
        if global_path is None or step % REPLAN == 0:
            gp = pa.plan((robot.x, robot.y), GOAL, pm)
            if gp is None: gp = pa.plan((robot.x, robot.y), GOAL, env.obstacle_map)
            if gp is None: robot.update(0, 0.5, DT); continue
            global_path = gp
        wp = GOAL
        for pt in global_path:
            if np.hypot(pt[0]-robot.x, pt[1]-robot.y) >= LOOKAHEAD: wp=pt; break
        v, w = dwa.plan(robot, wp, ranges, lidar, env=env)
        robot.update(v, w, DT)
        if env.is_obstacle(robot.x, robot.y):
            coll += 1; robot.update(-0.5, 0.9, DT*6)
            global_path = None; dwa._stuck_count = 0
        dx=robot.x-prev[0]; dy=robot.y-prev[1]; plen+=np.hypot(dx,dy); prev=(robot.x,robot.y)
        if step % REPLAN == 0:
            renderer.capture(step, robot, occ, global_path, ranges, lidar, v, w)
        dist = np.hypot(robot.x-GOAL[0], robot.y-GOAL[1])
        if step % 100 == 0:
            print(f"  step {step:4d}  ({robot.x:.1f},{robot.y:.1f})"
                  f"  dist={dist:.1f}m  frames={renderer.frame_id}")
        if dist < 0.5:
            for _ in range(15):
                renderer.capture(step, robot, occ, global_path, ranges, lidar, 0, 0)
            print(f"  GOAL REACHED step={step} ({step*DT:.1f}s)")
            break

    total_frames = renderer.frame_id
    renderer.close()
    print(f"\n  Frames: {total_frames}  |  Encoding at {args.fps} fps …")
    cmd = ['ffmpeg', '-y', '-r', str(args.fps),
           '-i', f'{frame_dir}/frame_%05d.png',
           '-c:v', 'libx264', '-preset', 'fast', '-crf', '20',
           '-pix_fmt', 'yuv420p',
           '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
           output_mp4]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        mb = os.path.getsize(output_mp4)/1e6
        print(f"  Saved → {output_mp4}  ({mb:.1f} MB)")
    else:
        print(f"  ffmpeg error: {r.stderr[-200:]}")
    print(f"  Wall time: {time.time()-t0:.1f} s")


if __name__ == '__main__':
    main()
