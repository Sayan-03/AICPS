"""
preview_environments.py — Visualise All Environments Before Running

Generates two outputs:
  1.  results/environments/preview_<name>.png  — individual env image
  2.  results/environments/all_environments.png — 5-panel grid overview

Each panel shows:
  • Obstacle map (grey walls / pillars)
  • Start marker (green dot) and Goal star (yellow)
  • A* planned path on the TRUE map (dashed teal) — shows what the
    global planner will use before any LiDAR mapping
  • Metadata: name, difficulty, obstacle coverage %

Usage:
    python preview_environments.py
    python preview_environments.py --outdir /your/results/path
"""

import argparse, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

from environment import ENVIRONMENTS, DIFFICULTIES, START, GOAL
from a_star      import AStarPlanner

DIFF_COLORS = {
    "Easy"       : "#06d6a0",
    "Medium"     : "#ffd93d",
    "Medium-Hard": "#ff9f43",
    "Hard"       : "#ff6b6b",
    "Variable"   : "#a29bfe",
}
BG      = '#0d0d1a'
PANEL   = '#13132b'
TCOL    = '#cccccc'


def plan_path_on_env(env):
    """Return A* path on inflated true map, or None if unreachable."""
    pa  = AStarPlanner(env)
    inf = env.inflate(0.22)
    return pa.plan(START, GOAL, inf)


def draw_single(ax, env, path, title_extra=""):
    """Draw one environment panel onto `ax`."""
    ax.set_facecolor(PANEL)
    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.set_aspect('equal')
    ax.tick_params(colors='#666', labelsize=6)
    for sp in ax.spines.values():
        sp.set_edgecolor('#333')

    # Obstacle grid
    ax.imshow(env.obstacle_map.astype(float), origin='lower',
              extent=[0, env.width, 0, env.height],
              cmap='Greys', vmin=0, vmax=1.3, alpha=0.85, zorder=1)

    # A* planned path on true map
    if path and len(path) > 1:
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax.plot(px, py, '--', color='#4ecdc4', lw=1.4,
                alpha=0.85, zorder=3, label='A* path')
        ax.scatter(px[::8], py[::8], c='#4ecdc4', s=12,
                   alpha=0.6, zorder=4)

    # Start & goal
    ax.plot(*START, 'o', color='#06d6a0', ms=9, zorder=6)
    ax.annotate('S', START, color='#06d6a0', fontsize=7, fontweight='bold',
                xytext=(START[0] + 0.4, START[1] + 0.3), zorder=7)
    ax.plot(*GOAL, '*', color='#ffd93d', ms=14, zorder=6)
    ax.annotate('G', GOAL, color='#ffd93d', fontsize=7, fontweight='bold',
                xytext=(GOAL[0] - 1.2, GOAL[1] + 0.3), zorder=7)

    # Difficulty badge
    diff  = DIFFICULTIES.get(env.name.split('_')[0], "Variable")
    dcol  = DIFF_COLORS.get(diff, '#aaa')
    cov   = env.obstacle_coverage() * 100
    label = f"{env.name.upper()}\n{diff}  |  {cov:.0f}% obstacles"
    ax.set_title(label + title_extra, color=dcol,
                 fontsize=8, pad=4, fontweight='bold')
    ax.set_xlabel('x (m)', color='#666', fontsize=6)
    ax.set_ylabel('y (m)', color='#666', fontsize=6)

    # Path length annotation
    if path:
        pts = np.array(path)
        plen = np.sum(np.hypot(np.diff(pts[:,0]), np.diff(pts[:,1])))
        ax.text(0.97, 0.03,
                f"A* path: {plen:.1f} m\nWaypoints: {len(path)}",
                transform=ax.transAxes, color='#888', fontsize=5.5,
                ha='right', va='bottom', fontfamily='monospace',
                bbox=dict(fc=BG, ec='#333', alpha=0.7, pad=2))
    else:
        ax.text(0.5, 0.5, 'NO PATH\nFOUND', transform=ax.transAxes,
                color='#ff6b6b', fontsize=14, ha='center', va='center',
                fontweight='bold', alpha=0.6)


def save_individual(env, path, outdir):
    """Save one hi-res image for a single environment."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 7), facecolor=BG)
    draw_single(ax, env, path)

    # Legend
    handles = [
        mpatches.Patch(color='#4ecdc4', label='A* planned path (true map)'),
        plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='#06d6a0',
                   ms=8, label='Start'),
        plt.Line2D([0],[0], marker='*', color='w', markerfacecolor='#ffd93d',
                   ms=11, label='Goal'),
    ]
    ax.legend(handles=handles, loc='lower right', fontsize=6,
              facecolor=BG, labelcolor='white', framealpha=0.8)

    plt.tight_layout(pad=0.5)
    out = os.path.join(outdir, f"preview_{env.name}.png")
    fig.savefig(out, dpi=120, facecolor=BG, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved individual preview → {out}")
    return out


def save_grid(envs_paths, outdir):
    """Save a 1×5 grid overview of all environments."""
    n    = len(envs_paths)
    fig  = plt.figure(figsize=(n * 4.5, 5.5), facecolor=BG)
    gs   = GridSpec(1, n, figure=fig, left=0.03, right=0.97,
                    top=0.88, bottom=0.06, wspace=0.18)

    for i, (env, path) in enumerate(envs_paths):
        ax = fig.add_subplot(gs[0, i])
        draw_single(ax, env, path)

    fig.suptitle(
        'Autonomous Navigation — Environment Suite\n'
        'Team 12 AICPS  |  All environments navigated from S → G',
        color='white', fontsize=12, y=0.97)

    # Shared legend
    handles = [
        mpatches.Patch(facecolor='#555', edgecolor='white', label='Obstacle'),
        plt.Line2D([0],[0], ls='--', color='#4ecdc4', lw=1.5, label='A* path (true map)'),
        plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='#06d6a0',
                   ms=7, label='Start'),
        plt.Line2D([0],[0], marker='*', color='w', markerfacecolor='#ffd93d',
                   ms=10, label='Goal'),
    ]
    for col, (diff, dc) in enumerate(DIFF_COLORS.items()):
        handles.append(mpatches.Patch(facecolor=dc, label=f'● {diff}', alpha=0.8))

    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               fontsize=7, facecolor=BG, labelcolor='white',
               framealpha=0.7, bbox_to_anchor=(0.5, 0.0))

    out = os.path.join(outdir, "all_environments.png")
    fig.savefig(out, dpi=110, facecolor=BG, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved overview grid    → {out}")
    return out


def main():
    p = argparse.ArgumentParser(description='Preview all environments')
    p.add_argument('--outdir', default='results/environments',
                   help='Output directory for preview images')
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("\nGenerating environment previews …\n")
    envs_paths = []

    for name, factory in ENVIRONMENTS.items():
        print(f"  [{name}]", end='  ')
        env  = factory()
        path = plan_path_on_env(env)
        diff = DIFFICULTIES.get(name, "?")
        cov  = env.obstacle_coverage() * 100
        plen = 0.0
        if path:
            pts  = np.array(path)
            plen = float(np.sum(np.hypot(np.diff(pts[:,0]), np.diff(pts[:,1]))))
        status = "✅ path found" if path else "❌ NO PATH"
        print(f"difficulty={diff:<12}  coverage={cov:.1f}%  "
              f"A*_length={plen:.1f}m  {status}")
        save_individual(env, path, args.outdir)
        envs_paths.append((env, path))

    print()
    save_grid(envs_paths, args.outdir)
    print(f"\nAll previews saved to: {args.outdir}/\n")


if __name__ == '__main__':
    main()
