"""Path planners for robot navigation."""

import heapq
import random
from typing import Dict, List, Optional, Sequence

from entities import Position, Robot, Task
from environment import HospitalEnvironment, manhattan


class AStarPlanner:
    """Small grid-based A* planner for the hospital ward."""

    def plan(
        self,
        env: HospitalEnvironment,
        start: Position,
        goal: Position,
    ) -> Optional[List[Position]]:
        if not env.is_walkable(start) or not env.is_walkable(goal):
            return None
        if start == goal:
            return [start]

        frontier = [(0, start)]
        came_from: Dict[Position, Optional[Position]] = {start: None}
        cost_so_far: Dict[Position, int] = {start: 0}

        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal:
                return self._reconstruct_path(came_from, goal)

            for neighbor in env.neighbors(current):
                new_cost = cost_so_far[current] + 1
                if neighbor in cost_so_far and new_cost >= cost_so_far[neighbor]:
                    continue
                cost_so_far[neighbor] = new_cost
                priority = new_cost + manhattan(neighbor, goal)
                heapq.heappush(frontier, (priority, neighbor))
                came_from[neighbor] = current

        return None

    def next_step(
        self,
        env: HospitalEnvironment,
        start: Position,
        goal: Position,
    ) -> Optional[Position]:
        path = self.plan(env, start, goal)
        if path is None or len(path) < 2:
            return None
        return path[1]

    def _reconstruct_path(
        self,
        came_from: Dict[Position, Optional[Position]],
        goal: Position,
    ) -> List[Position]:
        path = [goal]
        current = goal
        while came_from[current] is not None:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path


class GeneticGlobalPlanner:
    """Assign tasks globally, then optimize each robot's task order with a tiny GA."""

    def __init__(
        self,
        seed: int = 0,
        population_size: int = 20,
        generations: int = 20,
        mutation_rate: float = 0.1,
    ):
        self.random = random.Random(seed + 2027)
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate

    def plan(self, env: HospitalEnvironment) -> Dict[int, List[int]]:
        robots = [robot for robot in env.robots if robot.battery > 0]
        tasks = env.available_tasks()
        if not robots or not tasks:
            return {robot.robot_id: [] for robot in env.robots}

        assignments = self._assign_tasks_to_robots(robots, tasks)
        ordered_plans: Dict[int, List[int]] = {robot.robot_id: [] for robot in env.robots}
        for robot in robots:
            robot_tasks = assignments.get(robot.robot_id, [])
            if not robot_tasks:
                continue
            ordered = self._optimize_order(env, robot, robot_tasks)
            ordered_plans[robot.robot_id] = [task.task_id for task in ordered]
        return ordered_plans

    def _assign_tasks_to_robots(
        self, robots: Sequence[Robot], tasks: Sequence[Task]
    ) -> Dict[int, List[Task]]:
        assignments: Dict[int, List[Task]] = {robot.robot_id: [] for robot in robots}
        estimated_load: Dict[int, int] = {robot.robot_id: 0 for robot in robots}

        sorted_tasks = sorted(
            tasks,
            key=lambda task: (-task.priority, task.deadline, task.task_id),
        )
        for task in sorted_tasks:
            best_robot = min(
                robots,
                key=lambda robot: estimated_load[robot.robot_id]
                + manhattan(robot.position, task.pickup)
                + manhattan(task.pickup, task.dropoff),
            )
            assignments[best_robot.robot_id].append(task)
            estimated_load[best_robot.robot_id] += (
                manhattan(best_robot.position, task.pickup)
                + manhattan(task.pickup, task.dropoff)
            )
        return assignments

    def _optimize_order(
        self, env: HospitalEnvironment, robot: Robot, tasks: Sequence[Task]
    ) -> List[Task]:
        if len(tasks) <= 1:
            return list(tasks)

        population = self._initial_population(tasks)
        for _ in range(self.generations):
            ranked = sorted(population, key=lambda order: self._fitness(env, robot.position, order))
            elites = ranked[:4]
            next_population = [list(order) for order in elites]
            while len(next_population) < self.population_size:
                parent_a = self._tournament(env, robot.position, ranked)
                parent_b = self._tournament(env, robot.position, ranked)
                child = self._crossover(parent_a, parent_b)
                self._mutate(child)
                next_population.append(child)
            population = next_population

        return min(population, key=lambda order: self._fitness(env, robot.position, order))

    def _initial_population(self, tasks: Sequence[Task]) -> List[List[Task]]:
        population = [list(tasks)]
        while len(population) < self.population_size:
            candidate = list(tasks)
            self.random.shuffle(candidate)
            population.append(candidate)
        return population

    def _fitness(self, env: HospitalEnvironment, start: Position, order: Sequence[Task]) -> float:
        position = start
        elapsed = env.time
        distance_cost = 0
        priority_reward = 0
        deadline_penalty = 0

        for task in order:
            to_pickup = manhattan(position, task.pickup)
            to_dropoff = manhattan(task.pickup, task.dropoff)
            elapsed += to_pickup + to_dropoff
            distance_cost += to_pickup + to_dropoff
            priority_reward += task.priority * max(1, task.deadline - elapsed) * 0.05
            if elapsed > task.deadline:
                deadline_penalty += (elapsed - task.deadline) * task.priority
            position = task.dropoff

        return distance_cost + deadline_penalty * 2.0 - priority_reward

    def _tournament(
        self, env: HospitalEnvironment, start: Position, ranked: Sequence[List[Task]]
    ) -> List[Task]:
        sample_size = min(3, len(ranked))
        candidates = self.random.sample(list(ranked), sample_size)
        return list(min(candidates, key=lambda order: self._fitness(env, start, order)))

    def _crossover(self, parent_a: Sequence[Task], parent_b: Sequence[Task]) -> List[Task]:
        if len(parent_a) < 2:
            return list(parent_a)
        start = self.random.randrange(len(parent_a))
        end = self.random.randrange(start, len(parent_a))
        child: List[Optional[Task]] = [None] * len(parent_a)
        child[start : end + 1] = parent_a[start : end + 1]

        used_ids = {task.task_id for task in child if task is not None}
        fill_tasks = [task for task in parent_b if task.task_id not in used_ids]
        fill_index = 0
        for index, task in enumerate(child):
            if task is None:
                child[index] = fill_tasks[fill_index]
                fill_index += 1
        return [task for task in child if task is not None]

    def _mutate(self, order: List[Task]) -> None:
        if len(order) < 2 or self.random.random() >= self.mutation_rate:
            return
        a, b = self.random.sample(range(len(order)), 2)
        order[a], order[b] = order[b], order[a]
