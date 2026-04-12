"""
run_experiment.py — Master Experiment Runner (Team 12 AICPS)

Runs the FULL pipeline for every environment:

  Step 1 — Preview all environments → saves PNG images showing the map,
            start/goal positions, and planned A* path on the true obstacle map.

  Step 2 — Navigate each environment:
            For each env: run the robot, capture video frames, encode MP4.

  Step 3 — Generate summary report:
            Multi-panel image comparing metrics across all environments.

Usage:
    python run_experiment.py                       # all 5 environments
    python run_experiment.py --envs sparse maze    # specific subset
    python run_experiment.py --no-video            # skip video encoding
    python run_experiment.py --outdir /your/path/results

Output structure:
    results/
    ├── environments/
    │   ├── all_environments.png       <- grid overview of all 5 maps
    │   ├── preview_sparse.png
    │   ├── preview_corridor.png
    │   ├── preview_cluttered.png
    │   ├── preview_maze.png
    │   └── preview_random_s42.png
    ├── sparse/
    │   ├── nav_sparse.mp4
    │   └── nav_frames/
    ├── corridor/   ...
    ├── cluttered/  ...
    ├── maze/       ...
    ├── random_s42/ ...
    └── summary_report.png             <- cross-environment comparison
"""

import argparse, os, time, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from environment        import ENVIRONMENTS, DIFFICULTIES, make_env, START, GOAL
from preview_environments import plan_path_on_env, draw_single, save_individual, save_grid
from a_star             import AStarPlanner
from navigate           import run_navigation


def parse_args():
    p = argparse.ArgumentParser(
        description='Run full experiment pipeline across all environments')
    p.add_argument('--envs', nargs='+', default=list(ENVIRONMENTS),
                   choices=list(ENVIRONMENTS),
                   help='Environments to run (default: all)')
    p.add_argument('--outdir',    default='results',
                   help='Base output directory')
    p.add_argument('--no-video',  action='store_true',
                   help='Skip video encoding (faster)')
    p.add_argument('--fps',       type=int, default=20)
    p.add_argument('--frame-every', type=int, default=3,
                   help='Video: 1 frame per N sim steps')
    p.add_argument('--seed',      type=int, default=0,
                   help='Random seed for LiDAR noise')
    return p.parse_args()


# ── Summary report ─────────────────────────────────────────────────────────────

def save_summary_report(all_results, outdir):
    """
    Generate a multi-panel summary image comparing all environments.
    Panels:
      Row 1: bar charts — sim time, path length, path efficiency, collisions
      Row 2: stacked bar showing breakdown success / timeout per env
    """
    names  = [r['env_name']   for r in all_results]
    labels = [n.replace('_s42','') for n in names]  # shorten random_s42 → random

    sim_times  = [r['sim_time']    for r in all_results]
    path_lens  = [r['path_length'] for r in all_results]
    effs       = [r['efficiency']  for r in all_results]
    colls      = [r['collisions']  for r in all_results]
    ok_flags   = [r['ok']          for r in all_results]

    BG, PANEL = '#0d0d1a', '#13132b'
    COLS = ['#4ecdc4', '#ffd93d', '#06d6a0', '#ff6b6b', '#a29bfe']
    bar_colors = [COLS[i % len(COLS)] for i in range(len(names))]
    fail_hatch = '//'

    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    gs  = GridSpec(2, 4, figure=fig, left=0.06, right=0.97,
                   top=0.88, bottom=0.10, wspace=0.35, hspace=0.45)

    metrics = [
        (gs[0, 0], sim_times,  'Simulated Time (s)',    'lower',  True),
        (gs[0, 1], path_lens,  'Path Length (m)',        'lower',  True),
        (gs[0, 2], effs,       'Path Efficiency',        'lower',  True),
        (gs[0, 3], colls,      'Collisions',             'lower',  False),
    ]

    for cell, vals, title, yloc, higher_better in metrics:
        ax = fig.add_subplot(cell)
        ax.set_facecolor(PANEL)
        bars = ax.bar(labels, vals, color=bar_colors, edgecolor='#222',
                      width=0.55)
        for bar, ok, v in zip(bars, ok_flags, vals):
            if not ok:
                bar.set_hatch(fail_hatch); bar.set_edgecolor('#ff6b6b')
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(vals)*0.02,
                    f'{v:.1f}', ha='center', va='bottom',
                    color='#ccc', fontsize=7)
        ax.set_title(title, color='#ccc', fontsize=9)
        ax.set_facecolor(PANEL)
        ax.tick_params(colors='#888', labelsize=7)
        ax.set_ylim(0, max(vals) * 1.25 + 0.01)
        for sp in ax.spines.values(): sp.set_edgecolor('#333')
        direction = "higher ↑ better" if higher_better else "lower ↓ better"
        ax.text(0.98, 0.98, direction, transform=ax.transAxes,
                color='#555', fontsize=5.5, ha='right', va='top')

    # Row 2: Environment snapshot mini-maps side-by-side
    for col, r in enumerate(all_results):
        ax = fig.add_subplot(gs[1, col] if col < 4 else gs[1, 3])
        if col >= 4:
            break
        env = make_env(r['env_name'].split('_s')[0]
                       if '_s' in r['env_name'] else r['env_name'])
        path = plan_path_on_env(env)
        draw_single(ax, env, path)
        status = "✅ REACHED" if r['ok'] else "❌ TIMEOUT"
        ax.set_title(
            f"{r['env_name'].upper()}  {status}\n"
            f"t={r['sim_time']:.0f}s  eff={r['efficiency']:.2f}  coll={r['collisions']}",
            color='#ccc', fontsize=7, pad=3)

    fig.suptitle(
        'Autonomous Navigation — Full Experiment Summary\n'
        'Team 12 AICPS  |  Hatched bars = goal not reached within 500 s sim',
        color='white', fontsize=12, y=0.95)

    # Shared legend
    import matplotlib.patches as mp
    handles = [
        mp.Patch(facecolor=COLS[i], label=labels[i]) for i in range(len(names))
    ]
    handles += [mp.Patch(facecolor='grey', hatch=fail_hatch,
                         edgecolor='#ff6b6b', label='Goal not reached')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               fontsize=7, facecolor=BG, labelcolor='white',
               framealpha=0.7, bbox_to_anchor=(0.5, 0.01))

    out = os.path.join(outdir, 'summary_report.png')
    fig.savefig(out, dpi=110, facecolor=BG, bbox_inches='tight')
    plt.close(fig)
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    env_outdir = os.path.join(args.outdir, 'environments')

    total_start = time.time()

    print("\n" + "=" * 65)
    print("  Autonomous Navigation — Full Experiment Pipeline")
    print("  Team 12 AICPS")
    print("=" * 65)
    print(f"\n  Environments : {args.envs}")
    print(f"  Output dir   : {args.outdir}/")
    print(f"  Video        : {'disabled (--no-video)' if args.no_video else f'{args.fps} fps'}")
    print()

    # ── STEP 1: Environment previews ─────────────────────────────────────
    print("─" * 65)
    print("  STEP 1 / 3  —  Environment Previews")
    print("─" * 65)
    os.makedirs(env_outdir, exist_ok=True)
    preview_envs_paths = []
    for name in args.envs:
        env = make_env(name)
        path = plan_path_on_env(env)
        diff = DIFFICULTIES.get(name, "?")
        cov  = env.obstacle_coverage() * 100
        plen = 0.0
        if path:
            pts  = np.array(path)
            plen = float(np.sum(np.hypot(np.diff(pts[:,0]), np.diff(pts[:,1]))))
        status = "✅ path found" if path else "❌ NO PATH FOUND"
        print(f"  [{name:<12}]  difficulty={diff:<12}  "
              f"coverage={cov:.1f}%  A*={plen:.1f}m  {status}")
        save_individual(env, path, env_outdir)
        preview_envs_paths.append((env, path))

    grid_out = save_grid(preview_envs_paths, env_outdir)
    print(f"\n  Overview grid → {grid_out}")

    # ── STEP 2: Navigate each environment ────────────────────────────────
    print()
    print("─" * 65)
    print("  STEP 2 / 3  —  Navigation + Video")
    print("─" * 65)

    all_results = []

    for name in args.envs:
        env = make_env(name)
        env_dir    = os.path.join(args.outdir, env.name)
        frame_dir  = os.path.join(env_dir, 'nav_frames')
        output_mp4 = os.path.join(env_dir, f'nav_{env.name}.mp4')
        os.makedirs(env_dir, exist_ok=True)

        print(f"\n  [{env.name.upper()}]  —  {env.description}")
        print(f"    Difficulty : {DIFFICULTIES.get(name, '?')}")
        print(f"    Coverage   : {env.obstacle_coverage()*100:.1f}%")
        print(f"    Running navigation …")

        result = run_navigation(
            env,
            seed          = args.seed,
            render_video  = not args.no_video,
            frame_dir     = frame_dir,
            output_mp4    = output_mp4,
            fps           = args.fps,
            frame_every   = args.frame_every,
            verbose       = True,
        )

        result['env_name'] = env.name
        all_results.append(result)

        status = "✅  GOAL REACHED" if result['ok'] else "❌  Did not reach goal"
        print(f"\n    {status}")
        print(f"    sim_time   : {result['sim_time']:.1f} s")
        print(f"    path_length: {result['path_length']:.2f} m")
        print(f"    efficiency : {result['efficiency']:.2f}")
        print(f"    collisions : {result['collisions']}")
        print(f"    wall_time  : {result['wall_time']:.1f} s")
        if result['video_path']:
            mb = os.path.getsize(result['video_path'])/1e6
            print(f"    video      : {result['video_path']}  ({mb:.1f} MB)")

        # Clean up raw frames to save disk space
        if not args.no_video and os.path.isdir(frame_dir):
            shutil.rmtree(frame_dir, ignore_errors=True)

    # ── STEP 3: Summary report ────────────────────────────────────────────
    print()
    print("─" * 65)
    print("  STEP 3 / 3  —  Summary Report")
    print("─" * 65)

    report_path = save_summary_report(all_results, args.outdir)
    print(f"\n  Summary report → {report_path}")

    # Print aggregate table
    print()
    print(f"  {'Environment':<14}  {'Status':<7}  "
          f"{'Sim(s)':>7}  {'Path(m)':>8}  {'Eff':>5}  {'Coll':>5}")
    print(f"  {'-'*14}  {'-'*7}  {'-'*7}  {'-'*8}  {'-'*5}  {'-'*5}")
    for r in all_results:
        ok_str = "OK" if r['ok'] else "FAIL"
        print(f"  {r['env_name']:<14}  {ok_str:<7}  "
              f"{r['sim_time']:7.1f}  {r['path_length']:8.2f}  "
              f"{r['efficiency']:5.2f}  {r['collisions']:5d}")

    succ = [r for r in all_results if r['ok']]
    if succ:
        print(f"\n  Averages (successful runs only):")
        print(f"    Sim time   : {np.mean([r['sim_time']    for r in succ]):.1f} s")
        print(f"    Path length: {np.mean([r['path_length'] for r in succ]):.1f} m")
        print(f"    Efficiency : {np.mean([r['efficiency']  for r in succ]):.2f}")
    print(f"  Success rate : {len(succ)}/{len(all_results)}"
          f"  ({len(succ)/len(all_results)*100:.0f}%)")

    print()
    print("=" * 65)
    print(f"  Total wall time : {time.time()-total_start:.1f} s")
    print(f"  All outputs in  : {os.path.abspath(args.outdir)}/")
    print("=" * 65)


if __name__ == '__main__':
    main()
