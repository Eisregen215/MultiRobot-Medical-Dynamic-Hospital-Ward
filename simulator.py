"""Simulation orchestration and summary metrics."""

import csv
from pathlib import Path
from typing import Dict, Optional

from agents import RobotController
from config import DEFAULT_CONFIG, VALID_STRATEGIES, SimulationConfig
from environment import HospitalEnvironment


RESULTS_DIR = Path("results")


def run_simulation(
    seed: int = 0,
    strategy: str = "greedy",
    num_robots: int = 2,
    num_staff: int = 6,
    sensor_noise: float = 0.0,
    max_steps: Optional[int] = None,
    render: bool = False,
    save_step_log: bool = False,
    save_trajectory: bool = False,
    save_trajectory_log: bool = False,
) -> Dict[str, object]:
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {sorted(VALID_STRATEGIES)}")

    config = SimulationConfig(
        width=DEFAULT_CONFIG.width,
        height=DEFAULT_CONFIG.height,
        max_steps=max_steps if max_steps is not None else DEFAULT_CONFIG.max_steps,
        num_robots=num_robots,
        num_staff=num_staff,
        num_delivery_tasks=DEFAULT_CONFIG.num_delivery_tasks,
        num_sample_tasks=DEFAULT_CONFIG.num_sample_tasks,
        sensor_noise=sensor_noise,
        robot_battery=DEFAULT_CONFIG.robot_battery,
        move_energy_cost=DEFAULT_CONFIG.move_energy_cost,
        wait_energy_cost=DEFAULT_CONFIG.wait_energy_cost,
        charging_rate=DEFAULT_CONFIG.charging_rate,
        near_miss_distance=DEFAULT_CONFIG.near_miss_distance,
        strategy=strategy,
        seed=seed,
    )
    env = HospitalEnvironment(config)
    controller = RobotController(strategy=strategy, seed=seed)

    if render:
        from visualizer import HospitalVisualizer

        visualizer = HospitalVisualizer(env, controller, summarize)
        return visualizer.run()

    step_log = []
    if save_step_log:
        step_log.append(step_summary(env))
    trajectory_log = []
    save_trajectory_data = save_trajectory or save_trajectory_log
    if save_trajectory_data:
        trajectory_log.extend(trajectory_summary(env))

    for _ in range(config.max_steps):
        if env.all_tasks_completed():
            break
        env.move_staff()
        moves = controller.choose_moves(env)
        env.apply_robot_moves(moves)
        env.advance_time()
        if save_step_log:
            step_log.append(step_summary(env))
        if save_trajectory_data:
            trajectory_log.extend(trajectory_summary(env))

    summary = summarize(env)
    if save_step_log:
        save_step_log_rows(step_log, strategy=strategy, seed=seed)
    if save_trajectory_data:
        save_trajectory_log_rows(trajectory_log, strategy=strategy, seed=seed)
    return summary


def summarize(env: HospitalEnvironment) -> Dict[str, object]:
    total_tasks = len(env.tasks)
    completed = [task for task in env.tasks if task.is_completed]
    delays = [(task.completed_at or env.time) - task.created_at for task in completed]
    total_path_length = sum(robot.path_length for robot in env.robots)
    energy_used = round(sum(robot.energy_used for robot in env.robots), 2)
    completed_count = len(completed)
    task_completion_rate = completed_count / total_tasks if total_tasks else 1.0

    return {
        "seed": env.config.seed,
        "strategy": env.config.strategy,
        "num_robots": env.config.num_robots,
        "num_staff": env.config.num_staff,
        "sensor_noise": env.config.sensor_noise,
        "completed_tasks": completed_count,
        "total_tasks": total_tasks,
        "task_completion_rate": round(task_completion_rate, 3),
        "mean_task_delay": round(sum(delays) / len(delays), 2) if delays else None,
        "collision_count": env.collision_count,
        "near_miss_count": env.near_miss_count,
        "deadline_violations": env.deadline_violations,
        "total_path_length": total_path_length,
        "energy_used": energy_used,
        "success": completed_count == total_tasks,
    }


def step_summary(env: HospitalEnvironment) -> Dict[str, object]:
    total_tasks = len(env.tasks)
    completed_tasks = len([task for task in env.tasks if task.is_completed])
    task_completion_rate = completed_tasks / total_tasks if total_tasks else 1.0
    mean_battery = (
        sum(robot.battery for robot in env.robots) / len(env.robots)
        if env.robots
        else 0.0
    )
    total_path_length = sum(robot.path_length for robot in env.robots)

    return {
        "step": env.time,
        "strategy": env.config.strategy,
        "seed": env.config.seed,
        "num_robots": env.config.num_robots,
        "num_staff": env.config.num_staff,
        "sensor_noise": env.config.sensor_noise,
        "completed_tasks": completed_tasks,
        "total_tasks": total_tasks,
        "task_completion_rate": round(task_completion_rate, 3),
        "collision_count": env.collision_count,
        "near_miss_count": env.near_miss_count,
        "deadline_violations": env.deadline_violations,
        "mean_battery": round(mean_battery, 2),
        "total_path_length": total_path_length,
    }


def save_step_log_rows(
    rows: list[Dict[str, object]],
    strategy: str,
    seed: int,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"step_log_{strategy}_seed{seed}.csv"
    fieldnames = [
        "step",
        "strategy",
        "seed",
        "num_robots",
        "num_staff",
        "sensor_noise",
        "completed_tasks",
        "total_tasks",
        "task_completion_rate",
        "collision_count",
        "near_miss_count",
        "deadline_violations",
        "mean_battery",
        "total_path_length",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def trajectory_summary(env: HospitalEnvironment) -> list[Dict[str, object]]:
    rows = []
    for robot in env.robots:
        rows.append(
            {
                "step": env.time,
                "strategy": env.config.strategy,
                "seed": env.config.seed,
                "robot_id": robot.robot_id,
                "x": robot.position[0],
                "y": robot.position[1],
                "battery": round(robot.battery, 2),
                "state": robot_state(env, robot.assigned_task_id, robot.carrying_task_id, robot.position),
            }
        )
    return rows


def robot_state(
    env: HospitalEnvironment,
    assigned_task_id: Optional[int],
    carrying_task_id: Optional[int],
    position: tuple[int, int],
) -> str:
    task = env.get_task(assigned_task_id)
    if task is None:
        if position == env.charging_dock.position:
            return "charging"
        return "returning_to_charger"
    if carrying_task_id is not None or task.picked_up:
        if task.task_type == "medicine_delivery":
            return "delivering_medicine"
        return "carrying_sample_to_lab"
    return "to_pickup"


def save_trajectory_log_rows(
    rows: list[Dict[str, object]],
    strategy: str,
    seed: int,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"trajectory_{strategy}_seed{seed}.csv"
    fieldnames = [
        "step",
        "strategy",
        "seed",
        "robot_id",
        "x",
        "y",
        "battery",
        "state",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path
