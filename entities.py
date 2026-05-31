"""Core dataclasses shared by agents and the environment."""

from dataclasses import dataclass
from typing import Optional, Tuple


Position = Tuple[int, int]


@dataclass(frozen=True)
class Location:
    name: str
    position: Position


@dataclass
class Task:
    task_id: int
    task_type: str
    pickup: Position
    dropoff: Position
    created_at: int = 0
    priority: int = 1
    deadline: int = 200
    assigned_robot_id: Optional[int] = None
    picked_up: bool = False
    completed_at: Optional[int] = None

    @property
    def is_completed(self) -> bool:
        return self.completed_at is not None


@dataclass
class Robot:
    robot_id: int
    position: Position
    battery: float
    carrying_task_id: Optional[int] = None
    assigned_task_id: Optional[int] = None
    path_length: int = 0
    energy_used: float = 0.0


@dataclass
class Staff:
    staff_id: int
    role: str
    position: Position


@dataclass(frozen=True)
class Obstacle:
    position: Position


@dataclass(frozen=True)
class PatientBed:
    bed_id: int
    position: Position
