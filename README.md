# 🏥 Adaptive Multi-Robot Medical Logistics

> A Python simulation of autonomous robot coordination in a dynamic hospital ward — built for the **Designing Intelligent Agents** coursework assignment at UNNC (COMP4125).

<p align="center">
  <img src="figures/fig_strategy_comparison.png" width="48%" alt="Strategy Comparison"/>
  <img src="figures/fig_robot_number_scaling.png" width="48%" alt="Robot Scaling"/>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Environment](#environment)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Commands](#commands)
- [Robot Strategies](#robot-strategies)
- [Experiments](#experiments)
- [Output Files](#output-files)
- [Project Structure](#project-structure)
- [Research Questions](#research-questions)

---

## Overview

This project simulates a **20 × 14 grid-based hospital ward** where multiple medical robots must autonomously deliver medicine to patient beds and collect lab samples — all while navigating around static obstacles, avoiding dynamic staff (nurses, doctors, patients), and managing limited battery levels.

The simulation compares **four distinct agent strategies** (random, greedy, A\*, and genetic algorithm) across four research questions involving varying robot counts, sensor noise, and staff density.

### Key Elements

| Element | Description |
|--------|-------------|
| 🤖 **Robots** | Autonomous agents that carry out delivery/sample tasks |
| 👨‍⚕️ **Staff** | Dynamic obstacles — nurses, doctors, and patients moving around the ward |
| 💊 **Medicine Cabinet** | Pickup point for medicine delivery tasks |
| ⚗️ **Lab Drop-off** | Delivery point for collected patient samples |
| ⚡ **Charging Dock** | Recharging station when robot batteries run low |
| 🛏️ **Patient Beds** | Drop-off locations for medicine deliveries |
| 🚧 **Obstacles** | Static walls that block movement |
| ⚠️ **Sensor Noise** | Simulated sensor uncertainty (0.0–0.3 probability) |

---

## Environment

```
 ╔══════════════════════════════════════════════════════════════╗
 ║  💊 MED    .    .    .    .    .    .    .    .  ⚗ LAB      ║
 ║   .      🛏️B1   .    .    .    .    .  🛏️B5   .    .         ║
 ║   .        .    🚧   🚧   🚧   🚧   🚧    .      .    .      ║
 ║   .      🛏️B2   🚧   🚧   🚧   🚧   🚧  🛏️B6   .    .      ║
 ║   .        .    🚧   🚧   .    .    🚧    .      .    .      ║
 ║   .      🛏️B3   🚧   🚧   .    .    🚧  🛏️B7   .    .      ║
 ║   .        .    🚧   🚧   🚧   🚧   🚧    .      .    .      ║
 ║   .      🛏️B4   🚧   🚧   🚧   🚧   🚧  🛏️B8   .    .      ║
 ║   .        .    .    .    .    .    .      .      .    .      ║
 ║  ⚡ CHG    .    .    .    .    .    .      .      .    .      ║
 ╚══════════════════════════════════════════════════════════════╝
```

- **Grid**: 20 columns × 14 rows
- **Obstacle wall**: Central vertical wall with a 2-cell gap passage
- **8 patient beds**: Arranged on both sides of the central wall
- **Fixed locations**: Medicine cabinet (top-left), Lab (top-right), Charging dock (bottom-left)
- **Staff agents**: 4–16 nurses, doctors, and patients with random walk movement
- **Battery model**: 500 energy units per robot; 1.0 per move, 0.1 per wait, 4.0 charging rate

---

## Installation

**Python 3.10+** recommended.

```bash
# Clone and enter the project
cd COMP4125_hospital_agents

# Install dependencies
pip install -r requirements.txt
```

### Requirements

| Package | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `pandas` | CSV I/O and data manipulation |
| `matplotlib` | Report figure generation |
| `Pillow` | Screenshot capture for visual demo |
| `scipy` | Statistical tests (optional) |

Tkinter is included with most Python distributions. If the visual demo fails to open, install `python3-tk` (Linux) or reinstall Python with Tcl/Tk support (Windows/macOS).

---

## Quick Start

```bash
# 1. Smoke test (small experiment)
python main.py quick

# 2. Watch the visual demo
python main.py demo --strategy astar --num-robots 3 --num-staff 8 --noise 0.1 --seed 0

# 3. Full workflow
python main.py experiment      # Run all experiments → results/raw_results.csv
python main.py representative  # Generate step & trajectory logs
python main.py plot            # Generate figures → figures/
```

---

## Commands

| Command | Description |
|---------|-------------|
| `python main.py quick` | Run a small headless experiment smoke test |
| `python main.py demo [opts]` | Launch the Tkinter visual demo |
| `python main.py experiment` | Run all batch experiments and save CSV results |
| `python main.py representative` | Generate step logs and trajectory logs for each strategy |
| `python main.py plot` | Generate report figures from CSV files |

### Demo Options

| Flag | Default | Description |
|------|---------|-------------|
| `--strategy` | `greedy` | `random`, `greedy`, `astar`, or `ga_global` |
| `--num-robots` | `2` | Number of robots (1–6) |
| `--num-staff` | `6` | Number of staff agents (4–16) |
| `--noise` | `0.0` | Sensor noise probability (0.0–0.3) |
| `--seed` | `0` | Random seed for reproducibility |

The demo opens a Tkinter window showing the hospital grid (left) and a live status panel (right). When the simulation completes or the max step limit is reached, a full-interface screenshot is automatically saved to `results/`.

---

## Robot Strategies

### `random`
Robots select tasks at random and move with noisy directional heuristics. No path planning — purely reactive. Serves as the baseline.

### `greedy`
Each robot greedily picks the nearest available task (Manhattan distance) and follows a BFS shortest-path step toward the target.

### `astar`
Robots select nearby tasks and navigate using **A\* grid-based path planning** with obstacle avoidance. Robots return to the charging dock when battery drops below a threshold.

### `ga_global`
A **genetic algorithm** (GA) assigns pending tasks across robots using a greedy load-balancing heuristic, then uses a GA to optimize each robot's task execution order. The GA evolves task sequences over generations, minimizing a cost function of path length, deadline penalties, and priority rewards. Robots execute their assigned task queues using A\* movement.

| Strategy | Path Planning | Task Assignment | Battery Aware |
|----------|:---:|:---:|:---:|
| `random` | ❌ | Random pick | ❌ |
| `greedy` | ✅ BFS | Nearest task | ❌ |
| `astar` | ✅ A\* | Nearest task | ✅ |
| `ga_global` | ✅ A\* | Greedy + GA order | ✅ |

---

## Experiments

Four experiments are run via `python main.py experiment`, each with **30 random seeds** to ensure statistical validity. Experiments 2–4 exclude the `random` strategy:

| # | Experiment | Variable | Values | Metrics |
|---|-----------|----------|--------|---------|
| 1 | **Strategy Comparison** | Strategy | all 4 strategies | Task delay, collisions |
| 2 | **Robot Scaling** | Robot count | 1, 2, 3, 4 | Collisions, mean delay |
| 3 | **Noise Sensitivity** | Sensor noise | 0.0, 0.1, 0.2, 0.3 | Delay, collisions, near-misses |
| 4 | **Staff Density** | Staff count | 4, 8, 12, 16 | Delay, collisions, energy, near-misses |

---

## Output Files

### Results (`results/`)

| File | Description |
|------|-------------|
| `raw_results.csv` | Per-run metrics for all experiments |
| `summary_results.csv` | Aggregated mean/std across seeds |
| `statistical_tests.csv` | Kruskal-Wallis and Mann-Whitney U test results |
| `step_log_<strategy>_seed<id>.csv` | Step-by-step task completion curves |
| `trajectory_<strategy>_seed<id>.csv` | Robot position traces over time |
| `demo_final_<strategy>_...png` | Final-frame screenshot from visual demo |

### Figures (`figures/`)

| Figure | Description |
|--------|-------------|
| `fig_strategy_comparison.png` | Box plots: mean task delay & collisions per strategy |
| `fig_robot_number_scaling.png` | Line plots: collisions & delay vs robot count |
| `fig_noise_sensitivity.png` | Line plots: delay, collisions & near-misses vs noise |
| `fig_staff_density_impact.png` | 2×2 grid: delay, collisions, near-misses & energy vs staff count |
| `fig_task_completion_curve.png` | Step-by-step task completion progress curves |

---

## Project Structure

```
COMP4125_hospital_agents/
│
├── main.py              # CLI entry point (argparse)
├── config.py            # SimulationConfig dataclass & defaults
├── entities.py          # Dataclasses: Robot, Task, Staff, Bed, etc.
├── environment.py       # HospitalEnvironment: grid, movement, collisions
├── agents.py            # RobotController: strategy dispatch logic
├── planners.py          # A* path planner & GA global task assigner
├── simulator.py         # Simulation loop, metrics, CSV logging
├── visualizer.py        # Tkinter canvas visualisation & screenshot
├── experiments.py       # Batch experiment runner (4 experiment configs)
├── plots.py             # Matplotlib report figure generation
│
├── requirements.txt     # Python dependencies
├── README.md            # This file
│
├── results/             # Output CSVs & demo screenshots
├── figures/             # Generated report figures (PNG, 300 DPI)
└── .matplotlib/         # Matplotlib config cache directory
```

---

## Research Questions

1. **Strategy Comparison** — Which agent strategy (random, greedy, A\*, GA Global) performs best under fixed conditions of 3 robots, 8 staff, and 10% sensor noise?

2. **Robot Number Scaling** — How does increasing the robot count (1→4) affect task completion speed versus collision rates? (greedy, A\*, GA Global only)

3. **Noise Sensitivity** — How robust is each strategy (greedy, A\*, GA Global) to increasing sensor noise (0.0→0.3)? Does A\* planning degrade gracefully?

4. **Staff Density Impact** — How does increasing staff count (4→16) affect strategy performance, near-misses, and energy consumption? (greedy, A\*, GA Global only)

Each question is addressed by a dedicated experiment with 30 random seeds per configuration, and visualized in the corresponding report figure.

---

## Notes

- The simulation is intentionally **simplified** — it demonstrates core intelligent-agent concepts (autonomous decision-making, path planning, task allocation, dynamic obstacles) rather than modeling a real hospital system.
- The genetic algorithm (`ga_global`) re-optimizes task plans each simulation step when unassigned tasks become available.
- All experiments use the same obstacle layout, patient beds, and fixed locations for fair comparison.
- Sensor noise causes robots to occasionally receive incorrect position information, simulating real-world perception uncertainty.
