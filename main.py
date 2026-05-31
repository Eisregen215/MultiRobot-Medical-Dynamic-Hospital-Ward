"""Command-line entry point for the hospital multi-robot coursework project."""

import argparse
from typing import Dict

from config import DEFAULT_CONFIG, VALID_STRATEGIES
from experiments import run_all_experiments
from plots import generate_plots
from simulator import run_simulation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Adaptive Multi-Robot Medical Logistics in a Dynamic Hospital Ward"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("quick", help="Run a small headless experiment smoke test.")

    demo = subparsers.add_parser("demo", help="Run the Tkinter visual demo.")
    demo.add_argument("--strategy", choices=sorted(VALID_STRATEGIES), default="greedy")
    demo.add_argument("--num-robots", type=int, default=DEFAULT_CONFIG.num_robots)
    demo.add_argument("--num-staff", type=int, default=DEFAULT_CONFIG.num_staff)
    demo.add_argument("--noise", type=float, default=DEFAULT_CONFIG.sensor_noise)
    demo.add_argument("--seed", type=int, default=DEFAULT_CONFIG.seed)

    subparsers.add_parser("experiment", help="Run all headless experiments and save CSV files.")
    subparsers.add_parser("representative", help="Generate representative step and trajectory logs.")
    subparsers.add_parser("plot", help="Generate report figures from experiment CSV files.")
    return parser


def print_summary(summary: Dict[str, object]) -> None:
    print("Simulation summary")
    print("------------------")
    for key, value in summary.items():
        print(f"{key}: {value}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "quick":
        run_all_experiments(quick=True)
        return

    if args.command == "demo":
        summary = run_simulation(
            seed=args.seed,
            strategy=args.strategy,
            num_robots=args.num_robots,
            num_staff=args.num_staff,
            sensor_noise=args.noise,
            max_steps=DEFAULT_CONFIG.max_steps,
            render=True,
        )
        print_summary(summary)
        return

    if args.command == "experiment":
        run_all_experiments(quick=False)
        return

    if args.command == "representative":
        run_representative()
        return

    if args.command == "plot":
        generate_plots()
        return


def run_representative() -> None:
    strategies = ["random", "greedy", "astar", "ga_global"]
    print("Generating representative logs")
    for strategy in strategies:
        print(f"- {strategy}")
        summary = run_simulation(
            strategy=strategy,
            seed=0,
            num_robots=3,
            num_staff=8,
            sensor_noise=0.1,
            render=False,
            save_step_log=True,
            save_trajectory=True,
        )
        print(
            f"  completed {summary['completed_tasks']}/{summary['total_tasks']} tasks, "
            f"collisions={summary['collision_count']}"
        )
    print("Representative logs saved in results/.")


if __name__ == "__main__":
    main()
