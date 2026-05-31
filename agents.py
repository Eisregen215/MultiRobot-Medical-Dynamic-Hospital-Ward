"""Robot decision policies for the hospital simulation."""

import random
from collections import deque
from typing import Dict, List, Optional

from entities import Position, Robot, Task
from environment import HospitalEnvironment, manhattan
from planners import AStarPlanner, GeneticGlobalPlanner


class RobotController:
    _STUCK_THRESHOLD = 8

    def __init__(self, strategy: str, seed: int = 0):
        self.strategy = strategy
        self.random = random.Random(seed + 1009)
        self.astar = AStarPlanner()
        self.ga_global = GeneticGlobalPlanner(seed=seed)
        self.ga_plans: Dict[int, List[int]] = {}
        self._stuck_counters: Dict[int, int] = {}
        self._last_positions: Dict[int, Position] = {}

    def choose_moves(self, env: HospitalEnvironment) -> Dict[int, Position]:
        if self.strategy == "ga_global":
            self._assign_ga_tasks(env)
        else:
            self._assign_tasks(env)
        moves: Dict[int, Position] = {}
        for robot in env.robots:
            if robot.battery <= 0:
                moves[robot.robot_id] = robot.position
                self._stuck_counters.pop(robot.robot_id, None)
                self._last_positions.pop(robot.robot_id, None)
                continue

            if self.strategy == "random":
                moves[robot.robot_id] = self._random_move(env, robot)
            elif self.strategy == "greedy":
                moves[robot.robot_id] = self._greedy_move(env, robot)
            elif self.strategy == "astar":
                moves[robot.robot_id] = self._astar_move(env, robot)
            elif self.strategy == "ga_global":
                moves[robot.robot_id] = self._ga_global_move(env, robot)
            else:
                raise ValueError(f"Unsupported strategy: {self.strategy}")

            self._update_stuck_counter(robot, moves[robot.robot_id])
            if self._stuck_counters.get(robot.robot_id, 0) >= self._STUCK_THRESHOLD:
                moves[robot.robot_id] = self._try_escape(env, robot)
        return moves

    def _assign_tasks(self, env: HospitalEnvironment) -> None:
        for robot in env.robots:
            if robot.assigned_task_id is not None:
                continue
            if self._should_charge(env, robot):
                continue
            task = self._select_task(env, robot)
            if task is not None:
                env.assign_task(robot, task)

    def _assign_ga_tasks(self, env: HospitalEnvironment) -> None:
        self._clean_ga_plans(env)
        if env.available_tasks():
            try:
                new_plans = self.ga_global.plan(env)
            except Exception:
                new_plans = {}
            for robot_id, task_ids in new_plans.items():
                if task_ids:
                    self.ga_plans.setdefault(robot_id, []).extend(task_ids)
                    for task_id in task_ids:
                        task = env.get_task(task_id)
                        if task is not None and not task.is_completed:
                            task.assigned_robot_id = robot_id

        for robot in env.robots:
            if robot.assigned_task_id is not None:
                continue
            if self._should_charge(env, robot):
                continue
            task = self._next_ga_task(env, robot)
            if task is None:
                task = self._select_task(env, robot)
            if task is not None:
                env.assign_task(robot, task)

    def _clean_ga_plans(self, env: HospitalEnvironment) -> None:
        active_task_ids = {
            task.task_id
            for task in env.tasks
            if not task.is_completed and task.assigned_robot_id is not None
        }
        for robot_id, plan in list(self.ga_plans.items()):
            self.ga_plans[robot_id] = [
                task_id
                for task_id in plan
                if task_id in active_task_ids
                and (env.get_task(task_id) is not None)
                and not env.get_task(task_id).is_completed
            ]

    def _next_ga_task(self, env: HospitalEnvironment, robot: Robot) -> Optional[Task]:
        plan = self.ga_plans.setdefault(robot.robot_id, [])
        while plan:
            task = env.get_task(plan.pop(0))
            if (
                task is not None
                and not task.is_completed
                and task.assigned_robot_id in {None, robot.robot_id}
            ):
                return task
        return None

    def _select_task(self, env: HospitalEnvironment, robot: Robot) -> Optional[Task]:
        tasks = env.available_tasks()
        if not tasks:
            return None
        if self.strategy == "random":
            weights = [max(task.deadline - env.time, 1) for task in tasks]
            total = sum(weights)
            if total > 0:
                return self.random.choices(tasks, weights=weights, k=1)[0]
            return self.random.choice(tasks)
        urgency_factor = 0.5
        return min(
            tasks,
            key=lambda task: manhattan(robot.position, task.pickup)
            + urgency_factor * max(0, env.time - task.deadline + task.priority * 20),
        )

    def _random_move(self, env: HospitalEnvironment, robot: Robot) -> Position:
        options = env.neighbors(robot.position, include_wait=True)
        if not options:
            return robot.position

        if self._should_charge(env, robot):
            task = env.get_task(robot.assigned_task_id)
            if task is not None and not task.picked_up:
                task.assigned_robot_id = None
                robot.assigned_task_id = None
            target: Optional[Position] = env.charging_dock.position
        else:
            target = env.target_for_robot(robot)

        if target is not None and self.random.random() < 0.65:
            current_distance = manhattan(robot.position, target)
            improving = [pos for pos in options if manhattan(pos, target) <= current_distance]
            if improving:
                return self.random.choice(improving)
        return self.random.choice(options)

    def _greedy_move(self, env: HospitalEnvironment, robot: Robot) -> Position:
        charging = self._should_charge(env, robot)
        if charging:
            task = env.get_task(robot.assigned_task_id)
            if task is not None and not task.picked_up:
                task.assigned_robot_id = None
                robot.assigned_task_id = None

        target = env.target_for_robot(robot)
        if target is None or charging:
            target = env.charging_dock.position
            if robot.position == target:
                return robot.position

        perceived_target = self._noisy_target(env, target)
        path_step = self._shortest_path_step(env, robot.position, perceived_target)
        if path_step is not None:
            return path_step

        options = env.neighbors(robot.position, include_wait=True)
        if not options:
            return robot.position
        return min(options, key=lambda pos: manhattan(pos, perceived_target))

    def _astar_move(self, env: HospitalEnvironment, robot: Robot) -> Position:
        target = self._astar_target(env, robot)
        if target is None:
            return robot.position

        perceived_target = self._noisy_target(env, target)
        step = self.astar.next_step(env, robot.position, perceived_target)
        if step is not None:
            return step
        return self._greedy_step_toward(env, robot, perceived_target)

    def _ga_global_move(self, env: HospitalEnvironment, robot: Robot) -> Position:
        target = self._astar_target(env, robot)
        if target is None:
            return robot.position

        perceived_target = self._noisy_target(env, target)
        step = self.astar.next_step(env, robot.position, perceived_target)
        if step is not None:
            return step
        return self._greedy_step_toward(env, robot, perceived_target)

    def _astar_target(self, env: HospitalEnvironment, robot: Robot) -> Optional[Position]:
        task = env.get_task(robot.assigned_task_id)

        # If the robot has already picked something up, finish that task first.
        if task is not None and task.picked_up:
            return task.dropoff

        if self._should_charge(env, robot):
            if task is not None and not task.picked_up:
                task.assigned_robot_id = None
                robot.assigned_task_id = None
            return env.charging_dock.position

        if task is not None:
            return task.pickup

        if robot.position != env.charging_dock.position:
            return env.charging_dock.position
        return None

    def _should_charge(self, env: HospitalEnvironment, robot: Robot) -> bool:
        task = env.get_task(robot.assigned_task_id)
        if task is not None and task.picked_up:
            return False

        distance_to_charger = manhattan(robot.position, env.charging_dock.position)
        reserve = 20
        if robot.battery <= distance_to_charger + reserve:
            return True
        if robot.position == env.charging_dock.position and robot.battery < env.config.robot_battery * 0.35:
            return True
        return False

    def _greedy_step_toward(
        self, env: HospitalEnvironment, robot: Robot, target: Position
    ) -> Position:
        options = env.neighbors(robot.position, include_wait=True)
        if not options:
            return robot.position
        return min(options, key=lambda pos: manhattan(pos, target))

    def _noisy_target(self, env: HospitalEnvironment, target: Position) -> Position:
        if env.config.sensor_noise <= 0 or self.random.random() >= env.config.sensor_noise:
            return target
        dx, dy = self.random.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
        noisy = (target[0] + dx, target[1] + dy)
        return noisy if env.is_walkable(noisy) else target

    def _shortest_path_step(
        self, env: HospitalEnvironment, start: Position, target: Position
    ) -> Optional[Position]:
        if start == target:
            return start

        queue = deque([start])
        came_from = {start: None}

        while queue:
            current = queue.popleft()
            if current == target:
                break

            neighbors = env.neighbors(current)
            self.random.shuffle(neighbors)
            neighbors.sort(key=lambda pos: manhattan(pos, target))
            for neighbor in neighbors:
                if neighbor in came_from:
                    continue
                came_from[neighbor] = current
                queue.append(neighbor)

        if target not in came_from:
            return None

        current = target
        while came_from[current] != start:
            current = came_from[current]
        return current

    def _update_stuck_counter(self, robot: Robot, proposed: Position) -> None:
        rid = robot.robot_id
        last = self._last_positions.get(rid)
        if last is not None and proposed == last:
            self._stuck_counters[rid] = self._stuck_counters.get(rid, 0) + 1
        else:
            self._stuck_counters[rid] = 0
        self._last_positions[rid] = robot.position

    def _try_escape(self, env: HospitalEnvironment, robot: Robot) -> Position:
        rid = robot.robot_id
        self._stuck_counters[rid] = 0
        self._last_positions.pop(rid, None)
        options = env.neighbors(robot.position, include_wait=False)
        if not options:
            return robot.position
        return self.random.choice(options)
