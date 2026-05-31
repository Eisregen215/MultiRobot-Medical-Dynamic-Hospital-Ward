"""Configuration values for the hospital logistics simulation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    width: int = 20
    height: int = 14
    max_steps: int = 700
    num_robots: int = 2
    num_staff: int = 6
    num_delivery_tasks: int = 8
    num_sample_tasks: int = 6
    sensor_noise: float = 0.0
    robot_battery: float = 500.0
    move_energy_cost: float = 1.0
    wait_energy_cost: float = 0.1
    charging_rate: float = 4.0
    near_miss_distance: int = 1
    strategy: str = "greedy"
    seed: int = 0


DEFAULT_CONFIG = SimulationConfig()

VALID_STRATEGIES = {"random", "greedy", "astar", "ga_global"}
