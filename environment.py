"""Hospital ward grid environment.

The environment owns static layout, tasks, staff movement, and collision
metrics. Robot decision making lives in agents.py.
"""

import random
from typing import Dict, Iterable, List, Optional, Set, Tuple

from config import SimulationConfig
from entities import Location, Obstacle, PatientBed, Position, Robot, Staff, Task


class HospitalEnvironment:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.random = random.Random(config.seed)
        self.time = 0

        self.medicine_cabinet = Location("medicine_cabinet", (1, 1))
        self.lab_dropoff = Location("lab_dropoff", (config.width - 2, 1))
        self.charging_dock = Location("charging_dock", (1, config.height - 2))

        self.obstacles: Set[Position] = set()
        self.patient_beds: List[PatientBed] = []
        self.robots: List[Robot] = []
        self.staff: List[Staff] = []
        self.tasks: List[Task] = []

        self.collision_count = 0
        self.near_miss_count = 0
        self._deadline_violated_tasks: Set[int] = set()

        self._build_layout()
        self._spawn_robots()
        self._spawn_staff()
        self._create_tasks()

    def _build_layout(self) -> None:
        # Two short walls create a ward-like corridor without blocking traversal.
        wall_x = self.config.width // 2
        for y in range(2, self.config.height - 2):
            if y not in {self.config.height // 2, self.config.height // 2 + 1}:
                self.obstacles.add((wall_x, y))

        bed_positions = [
            (4, 2),
            (4, 5),
            (4, 8),
            (4, 11),
            (self.config.width - 5, 3),
            (self.config.width - 5, 6),
            (self.config.width - 5, 9),
            (self.config.width - 5, 12),
        ]
        self.patient_beds = [
            PatientBed(i, pos)
            for i, pos in enumerate(bed_positions)
            if self.in_bounds(pos) and pos not in self.obstacles
        ]

    def _spawn_robots(self) -> None:
        start = self.charging_dock.position
        for robot_id in range(self.config.num_robots):
            pos = self._nearest_free_position((start[0] + robot_id, start[1]))
            self.robots.append(Robot(robot_id, pos, self.config.robot_battery))

    def _spawn_staff(self) -> None:
        roles = ["nurse", "doctor", "patient"]
        for staff_id in range(self.config.num_staff):
            self.staff.append(
                Staff(
                    staff_id=staff_id,
                    role=roles[staff_id % len(roles)],
                    position=self.random_free_position(avoid_robots=True),
                )
            )

    def _create_tasks(self) -> None:
        task_id = 0
        beds = self.patient_beds or [PatientBed(0, (self.config.width - 3, self.config.height - 3))]

        for _ in range(self.config.num_delivery_tasks):
            bed = self.random.choice(beds)
            self.tasks.append(
                Task(
                    task_id=task_id,
                    task_type="medicine_delivery",
                    pickup=self.medicine_cabinet.position,
                    dropoff=bed.position,
                    priority=2,
                    deadline=180,
                )
            )
            task_id += 1

        for _ in range(self.config.num_sample_tasks):
            bed = self.random.choice(beds)
            self.tasks.append(
                Task(
                    task_id=task_id,
                    task_type="sample_collection",
                    pickup=bed.position,
                    dropoff=self.lab_dropoff.position,
                    priority=3,
                    deadline=150,
                )
            )
            task_id += 1

        self.random.shuffle(self.tasks)

    def in_bounds(self, pos: Position) -> bool:
        x, y = pos
        return 0 <= x < self.config.width and 0 <= y < self.config.height

    def is_blocked(self, pos: Position) -> bool:
        return (not self.in_bounds(pos)) or pos in self.obstacles

    def is_walkable(self, pos: Position) -> bool:
        return self.in_bounds(pos) and pos not in self.obstacles

    def neighbors(self, pos: Position, include_wait: bool = False) -> List[Position]:
        x, y = pos
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        if include_wait:
            candidates.append(pos)
        return [candidate for candidate in candidates if self.is_walkable(candidate)]

    def random_free_position(self, avoid_robots: bool = False) -> Position:
        occupied = {staff.position for staff in self.staff}
        occupied.update(bed.position for bed in self.patient_beds)
        if avoid_robots:
            occupied.update(robot.position for robot in self.robots)

        for _ in range(1000):
            pos = (self.random.randrange(self.config.width), self.random.randrange(self.config.height))
            if self.is_walkable(pos) and pos not in occupied:
                return pos
        return self.charging_dock.position

    def _nearest_free_position(self, preferred: Position) -> Position:
        if self.is_walkable(preferred):
            return preferred
        frontier = [preferred]
        seen = {preferred}
        while frontier:
            current = frontier.pop(0)
            for candidate in self.neighbors(current):
                if candidate in seen:
                    continue
                if self.is_walkable(candidate):
                    return candidate
                seen.add(candidate)
                frontier.append(candidate)
        return self.charging_dock.position

    def get_task(self, task_id: Optional[int]) -> Optional[Task]:
        if task_id is None:
            return None
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def available_tasks(self) -> List[Task]:
        return [
            task
            for task in self.tasks
            if not task.is_completed and task.assigned_robot_id is None
        ]

    def incomplete_tasks(self) -> List[Task]:
        return [task for task in self.tasks if not task.is_completed]

    def assign_task(self, robot: Robot, task: Task) -> None:
        robot.assigned_task_id = task.task_id
        task.assigned_robot_id = robot.robot_id

    def target_for_robot(self, robot: Robot) -> Optional[Position]:
        task = self.get_task(robot.assigned_task_id)
        if task is None or task.is_completed:
            return None
        return task.dropoff if task.picked_up else task.pickup

    def update_robot_task_state(self, robot: Robot) -> None:
        task = self.get_task(robot.assigned_task_id)
        if task is None or task.is_completed:
            robot.assigned_task_id = None
            robot.carrying_task_id = None
            return

        if not task.picked_up and robot.position == task.pickup:
            task.picked_up = True
            robot.carrying_task_id = task.task_id

        if task.picked_up and robot.position == task.dropoff:
            task.completed_at = self.time
            robot.assigned_task_id = None
            robot.carrying_task_id = None

    def move_staff(self) -> None:
        robot_positions = {robot.position for robot in self.robots}
        for staff in self.staff:
            choices = self.neighbors(staff.position, include_wait=True)
            self.random.shuffle(choices)
            for candidate in choices:
                if candidate not in robot_positions:
                    staff.position = candidate
                    break

    def apply_robot_moves(self, proposed_moves: Dict[int, Position]) -> None:
        old_positions = {robot.robot_id: robot.position for robot in self.robots}
        staff_positions = {staff.position for staff in self.staff}
        proposed_counts: Dict[Position, int] = {}
        for pos in proposed_moves.values():
            proposed_counts[pos] = proposed_counts.get(pos, 0) + 1

        reserved_positions: Set[Position] = set()
        for robot in sorted(self.robots, key=lambda item: item.robot_id):
            proposed = proposed_moves.get(robot.robot_id, robot.position)
            if not self.is_walkable(proposed):
                proposed = robot.position

            winning_contested_move = (
                proposed_counts.get(proposed, 0) > 1
                and robot.robot_id
                == min(
                    other.robot_id
                    for other in self.robots
                    if proposed_moves.get(other.robot_id, other.position) == proposed
                )
            )
            blocked_by_robot = (
                proposed in reserved_positions
                or (proposed_counts.get(proposed, 0) > 1 and not winning_contested_move)
                or any(
                    other.robot_id != robot.robot_id
                    and proposed == old_positions[other.robot_id]
                    and proposed_moves.get(other.robot_id, other.position) == old_positions[other.robot_id]
                    for other in self.robots
                )
            )
            collided = proposed in staff_positions or blocked_by_robot

            if collided:
                self.collision_count += 1
                proposed = robot.position

            if proposed != robot.position:
                robot.position = proposed
                robot.path_length += 1
                robot.energy_used += self.config.move_energy_cost
                robot.battery = max(0.0, robot.battery - self.config.move_energy_cost)
            else:
                robot.energy_used += self.config.wait_energy_cost
                robot.battery = max(0.0, robot.battery - self.config.wait_energy_cost)

            if robot.position == self.charging_dock.position:
                robot.battery = min(
                    self.config.robot_battery,
                    robot.battery + self.config.charging_rate,
                )

            reserved_positions.add(robot.position)
            self.update_robot_task_state(robot)

        self._update_near_misses()

    def _update_near_misses(self) -> None:
        staff_positions = [staff.position for staff in self.staff]
        for robot in self.robots:
            for staff_pos in staff_positions:
                if manhattan(robot.position, staff_pos) <= self.config.near_miss_distance:
                    self.near_miss_count += 1

    def advance_time(self) -> None:
        self.time += 1
        for task in self.tasks:
            if (
                not task.is_completed
                and self.time > task.deadline
                and task.task_id not in self._deadline_violated_tasks
            ):
                self._deadline_violated_tasks.add(task.task_id)

    @property
    def deadline_violations(self) -> int:
        return len(self._deadline_violated_tasks)

    def all_tasks_completed(self) -> bool:
        return all(task.is_completed for task in self.tasks)


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
