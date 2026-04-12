# Autonomous Navigation of a Mobile Robot in Cluttered Environments
### Team 12 — AICPS Project | Clearpath Jackal Simulation

> **No ROS. No Gazebo. No Linux installation required.**
> Pure Python — runs headless on a GPU/Linux server and interactively on Windows/Mac.

---

## Verified Results

| Metric | Value |
|--------|-------|
| Success rate | **100%** (5/5 runs) |
| Avg simulated time to goal | **46.7 s** |
| Avg path length | **24.2 m** |
| Path efficiency | **0.97** (1.0 = straight line optimal) |
| Collisions | **0** |

---

## Project Spec vs Implementation Checklist

This maps every requirement from the AICPS Team 12 project document
to the corresponding code in this repository.

### Goal of the Project

| Requirement (from spec) | Done? | Where implemented |
|---|:---:|---|
| Navigate robot from start to goal as fast as possible | ✅ | `main.py` — full loop, goal check at 0.5 m threshold |
| No collision with obstacles during navigation | ✅ | DWA hard-rejects trajectories entering obstacles; collision recovery in `main.py` |
| Robot platform: Clearpath Jackal UGV | ✅ | `robot.py` — differential drive with Jackal velocity/acceleration limits |
| Environment has obstacles, narrow passages, complex layouts | ✅ | `environment.py` — 20×20 m world with 8 wall segments + 4 circular pillars |
| Minimise time taken to reach goal | ✅ | DWA velocity weight (γ=1.0) maximises forward speed; A* finds shortest path |

### Three Core Functions

| Requirement (from spec) | Done? | Where implemented |
|---|:---:|---|
| **Perception** — sense environment using onboard LiDAR | ✅ | `lidar_sensor.py` — 90-beam vectorised ray-caster, Gaussian noise σ=0.01 m |
| **Planning** — compute feasible optimised path | ✅ | `a_star.py` (global) + `dwa_planner.py` (local) |
| **Control** — generate motion commands (v, ω) | ✅ | `robot.py` — unicycle kinematics, commands issued every 0.1 s |
| Real-time decisions in dynamic/partially unknown environments | ✅ | A* replanning every 20 steps; DWA runs at every single step |

### Perception Module (Spec Section ii)

| Requirement (from spec) | Done? | Where implemented |
|---|:---:|---|
| 2D LiDAR sensor as input | ✅ | `lidar_sensor.py` — 90 beams, 5 m max range |
| Acquire LiDAR scan data | ✅ | `LidarSensor.scan()` called at every simulation step |
| Convert scan into local occupancy grid map | ✅ | `occupancy_grid.py` — log-odds Bayesian update per beam |
| Classify cells into free / occupied / unknown | ✅ | P > 0.55 → occupied · P < 0.45 → free · else → unknown |
| Continuously update map as robot moves | ✅ | `OccupancyGrid.update()` called every step |
| Output: spatial representation of obstacles | ✅ | `probability_map()` (float) and `binary_map()` (bool) methods |

### Global Path Planning (Spec Section iii)

| Requirement (from spec) | Done? | Where implemented |
|---|:---:|---|
| Use A\* search algorithm | ✅ | `a_star.py` — full A* with min-heap priority queue |
| Represent environment as a grid map | ✅ | 100×100 cell grid at 0.2 m/cell resolution |
| Treat each grid cell as a graph node | ✅ | A* operates on integer (gx, gy) node pairs |
| Assign movement costs to cell transitions | ✅ | Orthogonal cost = 1.0, diagonal cost = √2 (= 1.414) |
| Heuristic: Euclidean distance to goal | ✅ | `_h(x,y,gx,gy)` = `sqrt(dx^2 + dy^2)` in `a_star.py` |
| Iteratively expand nodes until goal reached | ✅ | Standard A* open-set loop with early exit |
| Output: waypoint sequence from start to goal | ✅ | Returns list of (x, y) world-coordinate waypoints |
| Obstacle inflation for safety margin | ✅ | `env.inflate(0.22)` expands all obstacles before planning |

### Local Path Planning and Obstacle Avoidance (Spec Section iv)

| Requirement (from spec) | Done? | Where implemented |
|---|:---:|---|
| Use Dynamic Window Approach (DWA) | ✅ | `dwa_planner.py` — full DWA velocity sampling |
| Evaluate set of possible velocity commands | ✅ | 10 × 16 = 160 candidate (v, ω) pairs sampled per step |
| Avoid collisions | ✅ | Hard-rejects any trajectory whose path enters a true obstacle cell |
| Move toward goal | ✅ | Heading alignment score: α · heading in DWA objective |
| Maintain safe clearance from obstacles | ✅ | Clearance score: β · clearance from LiDAR hit-points |
| Maximise forward progress | ✅ | Velocity score: γ · velocity in DWA objective |
| Predict robot trajectory per candidate velocity | ✅ | `_sim()` — 2.0 s Euler-integrated forward simulation per candidate |
| Evaluate using scoring function | ✅ | `score = α·heading + β·clearance + γ·velocity` |
| Fallback when all candidates rejected | ✅ | Pure-Pursuit controller + LiDAR braking in `_fallback()` |

### Control Module (Spec Section v)

| Requirement (from spec) | Done? | Where implemented |
|---|:---:|---|
| Convert planner output to velocity commands | ✅ | DWA returns (v, ω); passed directly to `robot.update()` |
| Linear velocity v — forward motion | ✅ | Clipped to [−0.5, 2.0] m/s; Jackal max = 2.0 m/s |
| Angular velocity ω — rotation | ✅ | Clipped to [−1.5, +1.5] rad/s |
| Guide robot along planned path | ✅ | 1.0 m lookahead waypoint selection on global path |

### Full Navigation Algorithm (from Spec Pseudocode)

| Algorithm step | Done? | Code location |
|---|:---:|---|
| 1. Initialise occupancy grid map | ✅ | `OccupancyGrid.__init__()` |
| 2. Loop: while robot has not reached goal | ✅ | `for step in range(MAX_STEPS)` in `main.py` |
| 2a. Read LiDAR sensor data | ✅ | `ranges = lidar.scan(robot, env)` |
| 2b. Update occupancy grid map | ✅ | `occ.update(robot, lidar, ranges)` |
| 2c. If no global path: run A* from S to G | ✅ | `pa.plan(...)` every 20 steps or when `global_path is None` |
| 2d. Select next waypoint on global path | ✅ | Lookahead walk — first point >= 1.0 m ahead of robot |
| 2e. Generate set of possible velocity commands | ✅ | DWA dynamic window sampling (10 × 16 grid) |
| 2f. Predict trajectory + check collision per candidate | ✅ | `_sim()` + `_hit_true()` in `dwa_planner.py` |
| 2g. Evaluate trajectory using scoring function | ✅ | `score = α·head + β·clr + γ·vel` |
| 2h. Select velocity with highest score | ✅ | argmax over sampled candidates |
| 2i. Send velocity command to robot | ✅ | `robot.update(v, w, DT)` |
| 3. Stop robot when goal is reached | ✅ | `robot.update(0, 0, DT)` + break when dist < 0.5 m |

### Simulation Environment and Software Architecture (Spec Sections i–ii)

| Requirement (from spec) | Done? | Where implemented |
|---|:---:|---|
| Virtual model of robot in simulation | ✅ | `robot.py` — full kinematic model |
| Simulated sensors | ✅ | `lidar_sensor.py` — vectorised ray-cast LiDAR with noise |
| Obstacle environment to navigate | ✅ | `environment.py` — 8 rect wall segments + 4 circular pillars |
| ROS Sensor Node — publishes `/scan` | ✅ (Python equiv.) | `LidarSensor.scan()` |
| ROS Mapping Node — publishes `/map` | ✅ (Python equiv.) | `OccupancyGrid.update()` |
| ROS Global Planner Node — publishes `/global_path` | ✅ (Python equiv.) | `AStarPlanner.plan()` |
| ROS Local Planner Node — publishes `/cmd_vel` | ✅ (Python equiv.) | `DWAPlanner.plan()` |
| ROS Control Node | ✅ (Python equiv.) | `Robot.update()` |
| Visualisation (RViz equivalent) | ✅ | `visualizer.py` — live dual-panel matplotlib display |
| Video/animation output | ✅ (bonus) | `make_video.py` — 4-panel MP4 via ffmpeg |

### Testing and Evaluation (Spec Section viii)

| Metric (from spec) | Done? | Result |
|---|:---:|---|
| Success rate — goal reached without collision | ✅ | **100%** (5/5 runs) |
| Time taken to reach goal | ✅ | **46.7 s** average simulated time |
| Number of collisions | ✅ | **0** across all runs |
| Path efficiency | ✅ | **0.97** (straight-line = 23.3 m, actual avg = 24.2 m) |

---

## File Structure

```
autonomous_nav/
├── main.py            <- Entry point — run this to start the simulation
├── environment.py     <- 2D world (rectangular + circular obstacles)
├── robot.py           <- Clearpath Jackal differential-drive model
├── lidar_sensor.py    <- Vectorised 2D LiDAR via NumPy ray-casting
├── occupancy_grid.py  <- Log-odds Bayesian map + Bresenham ray tracing
├── a_star.py          <- A* global path planner (8-directional grid)
├── dwa_planner.py     <- DWA local planner + Pure Pursuit fallback
├── visualizer.py      <- Real-time matplotlib dual-panel display
├── make_video.py      <- Renders full simulation run as MP4
├── evaluate.py        <- Batch evaluation across N seeds + metrics chart
├── requirements.txt   <- pip dependencies (numpy, matplotlib, scipy)
└── results/           <- Created automatically on first run
    ├── nav_demo.mp4               (video from make_video.py)
    ├── evaluation_results.png     (bar chart from evaluate.py)
    └── nav_frames/                (raw PNG frames used to build the video)
```

---

## Step 0 — Configure Output Paths (one-time setup, before anything else)

Two files contain hardcoded output paths pointing to Team 12's server directory.
**You must update these to your own directory before running.** This is a
one-time change.

### `evaluate.py` — around line 123, inside `main()`

Open the file and find:

```python
# BEFORE — Team 12's path (change this):
out = '/home/ai21ch3ai19/sayan_ghosh/AICPS/autonomous_nav/autonomous_nav/results/evaluation_results.png'
```

Change it to your path, keeping `results/evaluation_results.png` at the end:

```python
# AFTER — your path:
out = '/home/YOUR_USERNAME/YOUR_PATH/autonomous_nav/results/evaluation_results.png'
```

To edit on the server:
```bash
nano evaluate.py
# Ctrl+W  to search, type: evaluation_results
# Edit the line with your path
# Ctrl+X -> Y -> Enter  to save
```

### `make_video.py` — lines 38–39, near the top of the file

Find these two lines:

```python
# BEFORE — Team 12's paths (change these):
FRAME_DIR  = '/home/ai21ch3ai19/sayan_ghosh/AICPS/autonomous_nav/autonomous_nav/results/nav_frames'
OUTPUT_MP4 = '/home/ai21ch3ai19/sayan_ghosh/AICPS/autonomous_nav/autonomous_nav/results/nav_demo.mp4'
```

Change them to your paths:

```python
# AFTER — your paths:
FRAME_DIR  = '/home/YOUR_USERNAME/YOUR_PATH/autonomous_nav/results/nav_frames'
OUTPUT_MP4 = '/home/YOUR_USERNAME/YOUR_PATH/autonomous_nav/results/nav_demo.mp4'
```

To edit on the server:
```bash
nano make_video.py
# Ctrl+W to search, type: FRAME_DIR
# Edit both lines with your paths
# Ctrl+X -> Y -> Enter  to save
```

> You do **not** need to create the `results/` folder yourself. Both scripts
> call `os.makedirs(..., exist_ok=True)` and create it automatically.

---

## Full Reproduction — GPU Server (Linux, no display)

Run every command from inside the `autonomous_nav/` directory.

### Step 1 — Go to the project folder

```bash
cd /home/ai21ch3ai19/sayan_ghosh/AICPS/autonomous_nav/autonomous_nav
```

Verify all source files are present:

```bash
ls *.py
```

Expected output:
```
a_star.py  dwa_planner.py  environment.py  evaluate.py
lidar_sensor.py  main.py  make_video.py  occupancy_grid.py
robot.py  visualizer.py
```

If any file is missing, re-upload from the project zip before continuing.

---

### Step 2 — Install Python dependencies

```bash
pip install numpy matplotlib scipy --break-system-packages
```

If you get a permissions error, try:
```bash
pip install numpy matplotlib scipy --user
```

Verify it worked:
```bash
python -c "import numpy, matplotlib, scipy; print('All dependencies OK')"
```

---

### Step 3 — Update output paths (see Step 0 above)

Quick check to confirm the paths are yours:
```bash
grep "evaluation_results.png" evaluate.py
grep "FRAME_DIR\|OUTPUT_MP4" make_video.py | head -2
```

Both should show paths under your home directory, not `/home/ai21ch3ai19/...`

---

### Step 4 — Sanity check run (~12 seconds)

Runs the full navigation once — no display, no files saved — to confirm
everything works before committing to longer runs.

```bash
python main.py --no-viz
```

Expected output:
```
============================================================
  Autonomous Navigation Simulation — Team 12 AICPS
============================================================
  Start : (1.5, 1.5)
  Goal  : (18.0, 18.0)
  Map   : 20x20 m,  resolution 0.2 m/cell
------------------------------------------------------------
  [ 100] pos=(5.8,3.6)  dist=18.9m  v=1.97m/s  w=0.03rad/s  coll=0
  [ 200] pos=(10.0,6.4)  dist=14.1m  v=2.00m/s  w=-0.07rad/s  coll=0
  [ 300] pos=(14.0,10.1)  dist=8.9m  v=1.99m/s  w=0.12rad/s  coll=0
  [ 400] pos=(16.3,14.5)  dist=3.9m  v=1.92m/s  w=-0.23rad/s  coll=0
============================================================
  RESULTS
============================================================
  GOAL REACHED!
  Steps          : 462
  Simulated time : 46.2 s
  Wall-clock     : 10.6 s
  Path length    : 24.22 m
  Straight-line  : 23.33 m
  Path efficiency: 0.97  (1.0 = optimal)
  Collisions     : 0
============================================================
```

---

### Step 5 — Batch evaluation for the report (~60 seconds)

Runs the simulation 5 independent times with different random seeds,
prints a results table, and saves a bar chart PNG.

```bash
python evaluate.py --runs 5
```

For more statistical confidence:
```bash
python evaluate.py --runs 10
```

Expected output (5 runs):
```
Running 5 evaluation episodes ...

  Run  1  OK  steps= 462  sim= 46.2s  path= 24.1m  eff=0.97  coll=0  (wall 10.8s)
  Run  2  OK  steps= 475  sim= 47.5s  path= 24.2m  eff=0.97  coll=0  (wall 11.4s)
  Run  3  OK  steps= 467  sim= 46.7s  path= 24.2m  eff=0.97  coll=0  (wall 10.9s)
  Run  4  OK  steps= 468  sim= 46.8s  path= 24.2m  eff=0.96  coll=0  (wall 11.0s)
  Run  5  OK  steps= 462  sim= 46.2s  path= 24.2m  eff=0.97  coll=0  (wall 11.2s)

==========================================================
  Runs            : 5
  Success rate    : 100%  (5/5)
  Avg sim time    : 46.7 s
  Avg path length : 24.2 m
  Avg efficiency  : 0.97
  Avg collisions  : 0.0
==========================================================

Chart saved -> .../results/evaluation_results.png
```

---

### Step 6 — Generate the simulation video (~2 minutes)

Renders every simulation step as a PNG frame then encodes all frames
into a single MP4 using ffmpeg. Video has 4 panels (see above).

```bash
python make_video.py
```

Options:
```bash
python make_video.py --fps 30      # smoother playback
python make_video.py --steps 300   # shorter clip, faster to render
```

Expected output:
```
Rendering simulation frames to .../results/nav_frames ...
  step  100  pos=(5.8,3.6)   dist=18.9m  frames=33   ETA~80s
  step  200  pos=(10.0,6.4)  dist=14.1m  frames=66   ETA~60s
  step  300  pos=(14.0,10.1) dist=8.9m   frames=100  ETA~40s
  step  400  pos=(16.3,14.5) dist=3.9m   frames=133  ETA~15s

  GOAL REACHED at step 462  (46.2 s sim)
      path=24.2m  collisions=0

Total frames: 169
Encoding MP4 at 20 fps ...
  Saved -> .../results/nav_demo.mp4  (0.5 MB)

Total wall time: ~115 s
```

---

### Step 7 — Copy results to your local machine

From a terminal **on your local Windows machine** (PowerShell or Git Bash):

```bash
# Copy the MP4 video
scp ai21ch3ai19@<SERVER_IP>:/home/ai21ch3ai19/sayan_ghosh/AICPS/autonomous_nav/autonomous_nav/results/nav_demo.mp4 .

# Copy the evaluation chart
scp ai21ch3ai19@<SERVER_IP>:/home/ai21ch3ai19/sayan_ghosh/AICPS/autonomous_nav/autonomous_nav/results/evaluation_results.png .
```

Replace `<SERVER_IP>` with the actual IP of your GPU server.

If you access the server via **VS Code Remote SSH**: open the Explorer panel,
navigate to `results/`, right-click the file, and choose **Download**.

---

## Algorithm Walkthrough

```
Every simulation step  (DT = 0.1 s):

1. LIDAR SCAN  [lidar_sensor.py]
   90 rays cast simultaneously using NumPy broadcasting (no Python loop).
   Each ray steps 0.1 m until it hits an obstacle or boundary.
   Returns 90 range values. Gaussian noise sigma=0.01 m is then added.

2. OCCUPANCY GRID UPDATE  [occupancy_grid.py]
   For each beam (every 3rd, sampled for speed):
     Cells along ray up to hit point  -> log-odds += -0.40  (more free)
     Cell at the hit point            -> log-odds += +0.85  (more occupied)
   Log-odds clamped to [-3.5, +3.5]. Converted to probability on demand.

3. GLOBAL PATH PLANNING  (every 20 steps)  [a_star.py]
   Obstacle map inflated by 0.22 m (safety buffer around all walls/pillars).
   A* searches 100x100 grid with Euclidean heuristic.
   Returns ordered list of (x, y) world-coordinate waypoints.

4. LOOKAHEAD WAYPOINT  [main.py]
   Walk the waypoint list; select the first point >= 1.0 m from the robot.
   This becomes the local navigation target for DWA this step.

5. DWA LOCAL PLANNING  [dwa_planner.py]
   Dynamic window = all (v, w) reachable within one step's acceleration limit.
   Sample 10 x 16 = 160 candidate velocity pairs uniformly.
   For each candidate:
     Simulate 2.0 s of forward motion (Euler integration, 0.1 s steps)
     Hard-reject if any point enters a true obstacle cell
     score = 2.0 * heading + 0.3 * clearance + 1.0 * velocity
   Return the highest-scoring admissible (v, w).
   If all candidates rejected: Pure Pursuit proportional heading control.

6. ROBOT UPDATE  [robot.py]
   x     += v * cos(theta) * DT
   y     += v * sin(theta) * DT
   theta += w * DT

7. GOAL CHECK  [main.py]
   If distance to goal < 0.5 m -> stop, print metrics, exit loop.
```

---

## Key Parameters

| Parameter | File | Default | What it controls |
|---|---|---|---|
| `PLAN_INFLATION` | `main.py` | 0.22 m | Safety margin inflated around obstacles for A* |
| `LOOKAHEAD_DIST` | `main.py` | 1.0 m | How far ahead on path the robot aims each step |
| `REPLAN_INTERVAL` | `main.py` | 20 | A* re-runs every N steps |
| `alpha` | `dwa_planner.py` | 2.0 | Weight on heading alignment in DWA score |
| `beta` | `dwa_planner.py` | 0.3 | Weight on obstacle clearance in DWA score |
| `gamma` | `dwa_planner.py` | 1.0 | Weight on forward speed in DWA score |
| `predict_time` | `dwa_planner.py` | 2.0 s | How far ahead DWA simulates each trajectory |
| `num_beams` | `main.py` | 90 | LiDAR beam count (fewer = faster) |
| `FRAME_EVERY` | `make_video.py` | 3 | Save 1 video frame every N simulation steps |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named matplotlib` | `pip install -r requirements.txt --break-system-packages` |
| `cannot connect to X display` | Always use `--no-viz` flag on the GPU server |
| `ModuleNotFoundError: No module named 'environment'` | Run from inside the `autonomous_nav/` directory, not from above it |
| `FileNotFoundError` when saving chart or video | Update the output paths in `evaluate.py` and `make_video.py` (Step 0) |
| `No path found` printed repeatedly | Reduce `PLAN_INFLATION` in `main.py` from 0.22 to 0.15 |
| `ffmpeg: command not found` | `sudo apt install ffmpeg` on the server, or ask your sysadmin |
| Video renders very slowly | Increase `FRAME_EVERY` in `make_video.py` from 3 to 6 |
| `scp` gives permission denied | Check server username and IP address are correct |

---

## Why Python Instead of ROS + Gazebo

ROS and Gazebo are a **communication framework** and **physics renderer** — they
are not the navigation algorithms. Every ROS node from the project spec has been
implemented as a standalone Python class with identical algorithms:

| Project spec (ROS node) | Python equivalent | Algorithm inside |
|---|---|---|
| Sensor Node — `/scan` | `LidarSensor.scan()` | Vectorised ray-casting |
| Mapping Node — `/map` | `OccupancyGrid.update()` | Log-odds Bayesian update |
| Global Planner — `/global_path` | `AStarPlanner.plan()` | A* with Euclidean heuristic |
| Local Planner — `/cmd_vel` | `DWAPlanner.plan()` | Dynamic Window Approach |
| Control Node | `Robot.update()` | Unicycle differential drive |
| RViz visualisation | `visualizer.py` | Matplotlib live panels |

All algorithmic contributions — A*, DWA, log-odds occupancy mapping, Bresenham
ray tracing, unicycle kinematics, obstacle inflation — are fully implemented.
The only thing replaced is the infrastructure layer (ROS topics, Gazebo physics),
which adds no algorithmic value to this particular project.
