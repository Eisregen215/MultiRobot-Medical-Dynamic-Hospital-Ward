"""Generate coursework report figures from experiment CSV files."""

from pathlib import Path
from typing import Dict, Iterable, List
import os

import pandas as pd


RESULTS_PATH = Path("results") / "raw_results.csv"
FIGURES_DIR = Path("figures")
MPL_CONFIG_DIR = Path(".matplotlib")
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR.resolve()))

import matplotlib.pyplot as plt

PALETTE = {
    "bg":            "#f0f2f5",
    "floor_bottom":  "#eceff4",
    "floor_top":     "#f6f8fb",
    "grid":          "#dce3ea",
    "grid_dot":      "#c8d0d9",
    "panel_bg":      "#141a22",
    "panel_bg2":     "#1b2433",
    "panel_accent":  "#5b8dee",
    "robot":         ["#4361ee", "#f72585", "#06d6a0", "#7209b7", "#fb8500", "#219ebc"],
    "robot_trail":   ["#8db5ff", "#ff8cb3", "#6fffd4", "#c48aee", "#ffb366", "#7fd6e8"],
    "medicine":      ("#7209b7", "#9b5de5"),
    "lab":           ("#00a8a8", "#00d4d4"),
    "dock":          ("#fb8500", "#ffb703"),
    "obstacle":      ("#4a5568", "#5a6578"),
    "bed":           ("#a0c4ff", "#cae0ff"),
    "battery_high":  "#06d6a0",
    "battery_mid":   "#ffd166",
    "battery_low":   "#ef476f",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor":   PALETTE["floor_bottom"],
    "axes.edgecolor":   "#c8d0d9",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "font.family":        "DejaVu Sans",
    "axes.labelsize":     11,
    "axes.titlesize":     13,
    "axes.titleweight":   "bold",
    "legend.framealpha":  0.95,
    "legend.edgecolor":   "#c8d0d9",
    "legend.fancybox":    True,
    "grid.color":         PALETTE["grid"],
    "grid.alpha":         0.4,
    "grid.linewidth":     0.6,
})

DPI = 300

STRATEGY_ORDER = ["random", "greedy", "astar", "ga_global"]
STRATEGY_LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    "astar": "A*",
    "ga_global": "GA Global",
}
COLORS = {
    "random":    "#7f7f7f",
    "greedy":    "#4361ee",
    "astar":     "#06d6a0",
    "ga_global": "#f72585",
}


def generate_plots(raw_results_path: Path = RESULTS_PATH) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if raw_results_path.exists():
        df = pd.read_csv(raw_results_path)
        print(f"Reading {raw_results_path}")
        plot_strategy_comparison(df)
        plot_robot_number_scaling(df)
        plot_noise_sensitivity(df)
        plot_staff_density_impact(df)
    else:
        print(
            f"Warning: {raw_results_path} not found. "
            "Run 'python main.py experiment' to refresh aggregate figures."
        )

    plot_task_completion_curve()
    plot_trajectory_example()
    print(f"Saved figures to {FIGURES_DIR}")


def plot_strategy_comparison(df: pd.DataFrame) -> None:
    data = df[df["experiment"] == "experiment_1_strategy_comparison"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    _strategy_boxplot(
        axes[0],
        data,
        metric="mean_task_delay",
        title="Mean Task Delay Across Seeds",
        ylabel="Simulation steps",
    )
    _strategy_boxplot(
        axes[1],
        data,
        metric="collision_count",
        title="Collision Count Across Seeds",
        ylabel="Collisions per run",
    )

    fig.suptitle("Strategy Comparison")
    fig.tight_layout()
    _save(fig, "fig_strategy_comparison.png")


def plot_robot_number_scaling(df: pd.DataFrame) -> None:
    data = df[df["experiment"] == "experiment_2_robot_scaling"].copy()
    grouped = data.groupby(["strategy", "num_robots"], as_index=False).agg(
        mean_task_delay=("mean_task_delay", "mean"),
        mean_task_delay_std=("mean_task_delay", "std"),
        collision_count=("collision_count", "mean"),
        collision_count_std=("collision_count", "std"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for strategy in _present_strategies(grouped):
        strategy_df = grouped[grouped["strategy"] == strategy].sort_values("num_robots")
        _plot_error_line(
            axes[0],
            strategy_df,
            x="num_robots",
            y="collision_count",
            yerr="collision_count_std",
            strategy=strategy,
        )
        _plot_error_line(
            axes[1],
            strategy_df,
            x="num_robots",
            y="mean_task_delay",
            yerr="mean_task_delay_std",
            strategy=strategy,
        )

    axes[0].set_title("Collision Count vs Robot Count")
    axes[0].set_xlabel("Number of robots")
    axes[0].set_ylabel("Mean collisions per run")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Mean Delay vs Robot Count")
    axes[1].set_xlabel("Number of robots")
    axes[1].set_ylabel("Simulation steps")
    axes[1].grid(alpha=0.3)
    axes[1].legend(title="Strategy")

    fig.suptitle("Robot Number Scaling")
    fig.tight_layout()
    _save(fig, "fig_robot_number_scaling.png")


def plot_noise_sensitivity(df: pd.DataFrame) -> None:
    data = df[df["experiment"] == "experiment_3_noise_sensitivity"].copy()
    grouped = data.groupby(["strategy", "sensor_noise"], as_index=False).agg(
        mean_task_delay=("mean_task_delay", "mean"),
        mean_task_delay_std=("mean_task_delay", "std"),
        collision_count=("collision_count", "mean"),
        collision_count_std=("collision_count", "std"),
        near_miss_count=("near_miss_count", "mean"),
        near_miss_count_std=("near_miss_count", "std"),
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for strategy in _present_strategies(grouped):
        strategy_df = grouped[grouped["strategy"] == strategy].sort_values("sensor_noise")
        _plot_error_line(
            axes[0],
            strategy_df,
            x="sensor_noise",
            y="mean_task_delay",
            yerr="mean_task_delay_std",
            strategy=strategy,
        )
        _plot_error_line(
            axes[1],
            strategy_df,
            x="sensor_noise",
            y="collision_count",
            yerr="collision_count_std",
            strategy=strategy,
        )
        _plot_error_line(
            axes[2],
            strategy_df,
            x="sensor_noise",
            y="near_miss_count",
            yerr="near_miss_count_std",
            strategy=strategy,
        )

    axes[0].set_title("Mean Delay vs Sensor Noise")
    axes[0].set_xlabel("Sensor noise probability")
    axes[0].set_ylabel("Simulation steps")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Collisions vs Sensor Noise")
    axes[1].set_xlabel("Sensor noise probability")
    axes[1].set_ylabel("Mean collision count")
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Near Misses vs Sensor Noise")
    axes[2].set_xlabel("Sensor noise probability")
    axes[2].set_ylabel("Mean near-miss count")
    axes[2].grid(alpha=0.3)
    axes[2].legend(title="Strategy")

    fig.suptitle("Noise Sensitivity")
    fig.tight_layout()
    _save(fig, "fig_noise_sensitivity.png")


def plot_staff_density_impact(df: pd.DataFrame) -> None:
    data = df[df["experiment"] == "experiment_4_staff_density"].copy()
    grouped = data.groupby(["strategy", "num_staff"], as_index=False).agg(
        mean_task_delay=("mean_task_delay", "mean"),
        mean_task_delay_std=("mean_task_delay", "std"),
        collision_count=("collision_count", "mean"),
        collision_count_std=("collision_count", "std"),
        near_miss_count=("near_miss_count", "mean"),
        near_miss_count_std=("near_miss_count", "std"),
        energy_used=("energy_used", "mean"),
        energy_used_std=("energy_used", "std"),
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for strategy in _present_strategies(grouped):
        strategy_df = grouped[grouped["strategy"] == strategy].sort_values("num_staff")
        _plot_error_line(
            axes[0][0],
            strategy_df,
            x="num_staff",
            y="mean_task_delay",
            yerr="mean_task_delay_std",
            strategy=strategy,
        )
        _plot_error_line(
            axes[0][1],
            strategy_df,
            x="num_staff",
            y="collision_count",
            yerr="collision_count_std",
            strategy=strategy,
        )
        _plot_error_line(
            axes[1][0],
            strategy_df,
            x="num_staff",
            y="near_miss_count",
            yerr="near_miss_count_std",
            strategy=strategy,
        )
        _plot_error_line(
            axes[1][1],
            strategy_df,
            x="num_staff",
            y="energy_used",
            yerr="energy_used_std",
            strategy=strategy,
        )

    axes[0][0].set_title("Mean Delay vs Staff Count")
    axes[0][0].set_xlabel("Number of staff")
    axes[0][0].set_ylabel("Simulation steps")
    axes[0][0].grid(alpha=0.3)

    axes[0][1].set_title("Collisions vs Staff Count")
    axes[0][1].set_xlabel("Number of staff")
    axes[0][1].set_ylabel("Mean collision count")
    axes[0][1].grid(alpha=0.3)

    axes[1][0].set_title("Near Misses vs Staff Count")
    axes[1][0].set_xlabel("Number of staff")
    axes[1][0].set_ylabel("Mean near-miss count")
    axes[1][0].grid(alpha=0.3)

    axes[1][1].set_title("Energy Used vs Staff Count")
    axes[1][1].set_xlabel("Number of staff")
    axes[1][1].set_ylabel("Mean energy used")
    axes[1][1].grid(alpha=0.3)
    axes[1][1].legend(title="Strategy")

    fig.suptitle("Staff Density Impact")
    fig.tight_layout()
    _save(fig, "fig_staff_density_impact.png")


def plot_task_completion_curve() -> None:
    step_logs = load_step_logs()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    if step_logs.empty:
        ax.text(
            0.5,
            0.5,
            "No real step logs available.\nRun: python main.py representative",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
        )
    else:
        for strategy in _present_strategies(step_logs):
            strategy_df = step_logs[step_logs["strategy"] == strategy]
            curve = _mean_step_curve(strategy_df, "task_completion_rate")
            ax.plot(
                curve["step"],
                curve["task_completion_rate"],
                linewidth=2,
                label=STRATEGY_LABELS[strategy],
                color=COLORS[strategy],
            )
        ax.legend(title="Strategy")

    ax.set_title("Task Completion Progress from Step Logs")
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Completed task fraction")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig_task_completion_curve.png")


def load_step_logs() -> pd.DataFrame:
    paths = sorted(Path("results").glob("step_log_*_seed*.csv"))
    if not paths:
        print("Warning: no real step logs found. Run 'python main.py representative'.")
        return pd.DataFrame()
    existing = pd.concat([pd.read_csv(path, nrows=1) for path in paths], ignore_index=True)
    present = set(existing["strategy"].unique())
    missing = [strategy for strategy in STRATEGY_ORDER if strategy not in present]
    if missing:
        print(
            "Warning: missing step logs for "
            f"{', '.join(missing)}. Run 'python main.py representative' to refresh them."
        )
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)


def _mean_step_curve(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    max_step = int(df["step"].max())
    filled_runs = []
    for _, run_df in df.groupby(["strategy", "seed", "num_robots", "num_staff", "sensor_noise"]):
        run_df = run_df.sort_values("step").set_index("step")
        run_df = run_df.reindex(range(max_step + 1)).ffill()
        run_df["step"] = run_df.index
        filled_runs.append(run_df[["step", metric]])
    combined = pd.concat(filled_runs, ignore_index=True)
    return combined.groupby("step", as_index=False)[metric].mean()


def plot_trajectory_example() -> None:
    trajectory_df = load_trajectory_log()
    width, height = 20, 14
    obstacles = _representative_obstacles(width, height)
    beds = [(4, 2), (4, 5), (4, 8), (4, 11), (15, 3), (15, 6), (15, 9), (15, 12)]
    medicine = (1, 1)
    lab_pos = (18, 1)
    charger = (1, 12)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_facecolor(PALETTE["floor_bottom"])
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_xticks(range(width))
    ax.set_yticks(range(height))
    ax.grid(color=PALETTE["grid"], linewidth=0.8)

    # Grid intersection dots – mirror visualizer grid style
    for x_coord in range(width + 1):
        for y_coord in range(height + 1):
            ax.plot(x_coord - 0.5, y_coord - 0.5, "o",
                    color=PALETTE["grid_dot"], markersize=1.8, zorder=0)

    # Obstacles (central wall)
    for ox, oy in obstacles:
        rect = plt.Rectangle(
            (ox - 0.45, oy - 0.45), 0.9, 0.9,
            facecolor=PALETTE["obstacle"][0],
            edgecolor=PALETTE["obstacle"][1], linewidth=1.5,
            zorder=2,
        )
        ax.add_patch(rect)

    # Patient beds
    for i, (bx, by) in enumerate(beds):
        bed_id = i + 1
        rect = plt.Rectangle(
            (bx - 0.4, by - 0.28), 0.8, 0.56,
            facecolor=PALETTE["bed"][0],
            edgecolor="#8899bb", linewidth=1,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(bx, by, f"B{bed_id}", ha="center", va="center",
                fontsize=6, fontweight="bold", color="#2d3a50", zorder=3)

    # Fixed locations
    _plot_location(ax, medicine, "MED", PALETTE["medicine"])
    _plot_location(ax, lab_pos, "LAB", PALETTE["lab"])
    _plot_location(ax, charger, "CHG", PALETTE["dock"])

    if trajectory_df.empty:
        ax.text(
            0.5, 0.5,
            "No real trajectory logs available.\nRun: python main.py representative",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=11,
        )
        ax.set_title("Robot Trajectories")
    else:
        for idx, (robot_id, robot_df) in enumerate(trajectory_df.groupby("robot_id")):
            robot_df = robot_df.sort_values("step")
            color = PALETTE["robot"][idx % len(PALETTE["robot"])]
            trail_color = PALETTE["robot_trail"][idx % len(PALETTE["robot_trail"])]
            label = f"R{int(robot_id)}"

            # Glow / trail effect – wider low-alpha line behind thinner line
            ax.plot(
                robot_df["x"], robot_df["y"],
                linewidth=5, color=trail_color, alpha=0.35,
                solid_capstyle="round", zorder=4,
            )
            ax.plot(
                robot_df["x"], robot_df["y"],
                linewidth=2, color=color, alpha=0.9,
                solid_capstyle="round", zorder=5, label=label,
            )

            # Start marker (circle) and end marker (square)
            ax.scatter(
                robot_df["x"].iloc[0], robot_df["y"].iloc[0],
                color=color, marker="o", s=60, zorder=6,
                edgecolors="white", linewidth=1,
            )
            ax.scatter(
                robot_df["x"].iloc[-1], robot_df["y"].iloc[-1],
                color=color, marker="s", s=60, zorder=6,
                edgecolors="white", linewidth=1,
            )
            ax.text(
                robot_df["x"].iloc[0], robot_df["y"].iloc[0] - 0.35,
                label, color=color, fontsize=8, fontweight="bold",
            )

        strategy = trajectory_df["strategy"].iloc[0]
        seed = trajectory_df["seed"].iloc[0]
        ax.set_title(
            f"Robot Trajectories ({STRATEGY_LABELS.get(strategy, strategy)}, seed {int(seed)})"
        )
        ax.legend(title="Robot", loc="upper right")

    ax.set_xlabel("Grid x")
    ax.set_ylabel("Grid y")
    fig.tight_layout()
    # fig_trajectory_example.png is no longer saved per project requirements


def load_trajectory_log() -> pd.DataFrame:
    paths = sorted(Path("results").glob("trajectory_*_seed*.csv"))
    if not paths:
        print("Warning: no real trajectory logs found. Run 'python main.py representative'.")
        return pd.DataFrame()

    preferred = Path("results") / "trajectory_ga_global_seed0.csv"
    if not preferred.exists():
        print(
            "Warning: trajectory_ga_global_seed0.csv is missing. "
            "Using the first available trajectory log."
        )
    path = preferred if preferred.exists() else paths[0]
    return pd.read_csv(path)


def _representative_obstacles(width: int, height: int) -> List[tuple]:
    wall_x = width // 2
    return [
        (wall_x, y)
        for y in range(2, height - 2)
        if y not in {height // 2, height // 2 + 1}
    ]


def _plot_location(ax, pos: tuple, label: str, colors: tuple) -> None:
    x, y = pos
    col_dark, col_light = colors
    rect = plt.Rectangle(
        (x - 0.45, y - 0.45), 0.9, 0.9,
        facecolor=col_dark, edgecolor=col_light, linewidth=2,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(x, y, label, ha="center", va="center", fontsize=7.5,
            fontweight="bold", color="white", zorder=3)


def _strategy_boxplot(ax, df: pd.DataFrame, metric: str, title: str, ylabel: str) -> None:
    strategies = _present_strategies(df)
    values = [df[df["strategy"] == strategy][metric].dropna() for strategy in strategies]
    labels = [STRATEGY_LABELS[strategy] for strategy in strategies]
    box = ax.boxplot(values, labels=labels, patch_artist=True, showmeans=True)
    for patch, strategy in zip(box["boxes"], strategies):
        patch.set_facecolor(COLORS[strategy])
        patch.set_alpha(0.45)
        patch.set_edgecolor("#26313d")
    for median in box["medians"]:
        median.set_color("#111111")
        median.set_linewidth(1.5)
    for mean in box["means"]:
        mean.set_marker("D")
        mean.set_markerfacecolor("white")
        mean.set_markeredgecolor("#111111")
        mean.set_markersize(4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)


def _plot_error_line(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    yerr: str,
    strategy: str,
) -> None:
    y_values = df[y].fillna(0)
    yerr_values = df[yerr].fillna(0)
    lower_err = yerr_values.clip(upper=y_values)
    upper_err = yerr_values
    ax.errorbar(
        df[x],
        y_values,
        yerr=[lower_err, upper_err],
        marker="o",
        linewidth=2,
        capsize=3,
        label=STRATEGY_LABELS[strategy],
        color=COLORS[strategy],
    )


def _order_strategies(df: pd.DataFrame) -> pd.DataFrame:
    order = {strategy: index for index, strategy in enumerate(STRATEGY_ORDER)}
    return df.sort_values("strategy", key=lambda column: column.map(order)).reset_index(drop=True)


def _present_strategies(df: pd.DataFrame) -> Iterable[str]:
    present = set(df["strategy"].unique())
    return [strategy for strategy in STRATEGY_ORDER if strategy in present]


def _save(fig, filename: str) -> None:
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")
