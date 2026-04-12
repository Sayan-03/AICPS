"""
visualizer.py — Real-Time Matplotlib Visualizer

Displays two panels side-by-side:
  LEFT  — True simulation environment (obstacles, robot, LiDAR hits, path)
  RIGHT — Built occupancy grid map (probability, robot pos, goal)

Works in both interactive (plt.ion) and headless (Agg backend) modes.
"""

import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


class Visualizer:
    def __init__(self, env, start, goal,
                 headless: bool = False,
                 output_dir: str = '/tmp/nav_frames'):
        self.env        = env
        self.goal       = goal
        self.headless   = headless
        self.output_dir = output_dir
        self._frame_id  = 0

        # Track the robot's actual path for plotting
        self._path_history: list = [list(start)]

        if headless:
            matplotlib.use('Agg')
        else:
            plt.ion()

        self.fig, (self.ax_sim, self.ax_map) = plt.subplots(
            1, 2, figsize=(15, 7))
        self.fig.patch.set_facecolor('#1a1a2e')

        for ax in (self.ax_sim, self.ax_map):
            ax.set_facecolor('#16213e')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_edgecolor('#444')

        plt.tight_layout(pad=2.0)

    # ── Public API ─────────────────────────────────────────────────────────

    def update(self, robot, occ_grid, global_path,
               lidar_ranges, lidar) -> None:
        """Re-draw both panels with current simulation state."""
        self._path_history.append([robot.x, robot.y])

        self._draw_sim(robot, global_path, lidar_ranges, lidar)
        self._draw_map(robot, occ_grid)

        self.fig.suptitle(
            f'Autonomous Navigation  |  Step: {self._frame_id}  |  '
            f'Pos: ({robot.x:.1f}, {robot.y:.1f})  |  '
            f'v={robot.v:.2f} m/s  ω={robot.w:.2f} rad/s',
            color='white', fontsize=11)

        plt.tight_layout(pad=2.0, rect=[0, 0, 1, 0.95])

        if self.headless:
            os.makedirs(self.output_dir, exist_ok=True)
            self.fig.savefig(
                f'{self.output_dir}/frame_{self._frame_id:05d}.png',
                dpi=80, facecolor=self.fig.get_facecolor())
        else:
            plt.pause(0.001)

        self._frame_id += 1

    def show_final(self) -> None:
        """Block until the user closes the window (interactive mode only)."""
        if not self.headless:
            plt.ioff()
            plt.show()

    # ── Drawing helpers ────────────────────────────────────────────────────

    def _draw_sim(self, robot, global_path, lidar_ranges, lidar) -> None:
        ax = self.ax_sim
        ax.cla()
        ax.set_facecolor('#16213e')
        ax.set_xlim(0, self.env.width)
        ax.set_ylim(0, self.env.height)
        ax.set_aspect('equal')
        ax.set_title('Simulation Environment', color='white', fontsize=10)
        ax.set_xlabel('x (m)', color='#aaa')
        ax.set_ylabel('y (m)', color='#aaa')

        # True obstacle map (grey fill)
        omap = self.env.obstacle_map.astype(float)
        ax.imshow(omap, origin='lower',
                  extent=[0, self.env.width, 0, self.env.height],
                  cmap='Greys', vmin=0, vmax=1, alpha=0.6, zorder=1)

        # LiDAR hit points (red dots)
        hx, hy = lidar.hit_points_world(robot, lidar_ranges)
        if len(hx):
            ax.scatter(hx, hy, c='#ff6b6b', s=2, alpha=0.6,
                       zorder=3, label='LiDAR hits')

        # LiDAR rays (faint lines, subsample)
        beam_angles = robot.theta + lidar.angles
        ex = robot.x + lidar_ranges * np.cos(beam_angles)
        ey = robot.y + lidar_ranges * np.sin(beam_angles)
        for i in range(0, len(lidar.angles), 10):
            ax.plot([robot.x, ex[i]], [robot.y, ey[i]],
                    color='#ff6b6b', linewidth=0.3, alpha=0.2, zorder=2)

        # Global planned path (dashed blue)
        if global_path and len(global_path) > 1:
            px = [p[0] for p in global_path]
            py = [p[1] for p in global_path]
            ax.plot(px, py, '--', color='#4ecdc4', linewidth=1.5,
                    alpha=0.8, zorder=4, label='Global path')

        # Actual robot trajectory (yellow trail)
        hist = np.array(self._path_history)
        if len(hist) > 1:
            ax.plot(hist[:, 0], hist[:, 1], '-', color='#ffd93d',
                    linewidth=1.2, alpha=0.6, zorder=4, label='Robot trail')

        # Robot body circle + heading arrow
        rcirc = mpatches.Circle(
            (robot.x, robot.y), robot.radius,
            color='#0f3460', ec='#4ecdc4', linewidth=2, zorder=5)
        ax.add_patch(rcirc)
        dx = robot.radius * 1.5 * np.cos(robot.theta)
        dy = robot.radius * 1.5 * np.sin(robot.theta)
        ax.annotate('', xy=(robot.x + dx, robot.y + dy),
                    xytext=(robot.x, robot.y),
                    arrowprops=dict(arrowstyle='->', color='#4ecdc4', lw=2),
                    zorder=6)

        # Start & goal markers
        ax.plot(*self._path_history[0], 'o', color='#06d6a0',
                markersize=10, zorder=7, label='Start')
        ax.plot(*self.goal, '*', color='#ffd93d',
                markersize=18, zorder=7, label='Goal')

        ax.legend(loc='upper right', fontsize=7,
                  facecolor='#1a1a2e', labelcolor='white',
                  framealpha=0.8, markerscale=1.2)
        ax.tick_params(colors='#aaa')

    def _draw_map(self, robot, occ_grid) -> None:
        ax = self.ax_map
        ax.cla()
        ax.set_facecolor('#16213e')
        ax.set_aspect('equal')
        ax.set_title('Occupancy Grid Map (built by robot)', color='white',
                     fontsize=10)
        ax.set_xlabel('x (m)', color='#aaa')
        ax.set_ylabel('y (m)', color='#aaa')

        prob = occ_grid.probability_map()
        ax.imshow(prob, origin='lower',
                  extent=[0, self.env.width, 0, self.env.height],
                  cmap='RdYlGn_r', vmin=0, vmax=1, zorder=1)

        ax.plot(robot.x, robot.y, 'o', color='#4ecdc4',
                markersize=7, zorder=3, label='Robot')
        ax.plot(*self.goal, '*', color='#ffd93d',
                markersize=14, zorder=3, label='Goal')

        ax.legend(loc='upper right', fontsize=7,
                  facecolor='#1a1a2e', labelcolor='white',
                  framealpha=0.8)
        ax.tick_params(colors='#aaa')

        # Colorbar annotation
        ax.text(0.01, 0.01, '■ Red = Obstacle  ■ Green = Free  □ Grey = Unknown',
                transform=ax.transAxes, color='#aaa', fontsize=6,
                verticalalignment='bottom')
