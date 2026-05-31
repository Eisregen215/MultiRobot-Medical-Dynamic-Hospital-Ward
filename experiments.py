"""Headless experiment runner for the hospital logistics project."""

from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List
import warnings

import pandas as pd

from simulator import run_simulation


RESULTS_DIR = Path("results")
RAW_RESULTS_PATH = RESULTS_DIR / "raw_results.csv"
SUMMARY_RESULTS_PATH = RESULTS_DIR / "summary_results.csv"
STAT_TESTS_PATH = RESULTS_DIR / "statistical_tests.csv"

METRIC_COLUMNS = [
    "completed_tasks",
    "task_completion_rate",
    "mean_task_delay",
    "collision_count",
    "near_miss_count",
    "deadline_violations",
    "total_path_length",
    "energy_used",
    "success",
]


def run_all_experiments(quick: bool = False) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs = build_experiment_runs(quick=quick)
    raw_rows: List[Dict[str, object]] = []
    total = len(runs)

    label = "quick experiment" if quick else "full experiment"
    print(f"Starting {label}: {total} simulations")

    current_group = None
    for index, params in enumerate(runs, start=1):
        if params["experiment"] != current_group:
            current_group = params["experiment"]
            print(f"\n{current_group}")

        print(
            f"[{index:03d}/{total:03d}] "
            f"strategy={params['strategy']} "
            f"robots={params['num_robots']} "
            f"staff={params['num_staff']} "
            f"noise={params['sensor_noise']} "
            f"seed={params['seed']}"
        )
        result = run_simulation(
            seed=params["seed"],
            strategy=params["strategy"],
            num_robots=params["num_robots"],
            num_staff=params["num_staff"],
            sensor_noise=params["sensor_noise"],
        )
        raw_rows.append({**params, **result})

    raw_df = pd.DataFrame(raw_rows)
    summary_df = summarize_results(raw_df)
    stats_df = run_statistical_tests(raw_df)

    if quick:
        raw_path = RESULTS_DIR / "quick_raw_results.csv"
        summary_path = RESULTS_DIR / "quick_summary_results.csv"
        stats_path = RESULTS_DIR / "quick_statistical_tests.csv"
    else:
        raw_path = RAW_RESULTS_PATH
        summary_path = SUMMARY_RESULTS_PATH
        stats_path = STAT_TESTS_PATH

    raw_df.to_csv(raw_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    stats_df.to_csv(stats_path, index=False)

    print(f"\nSaved raw results to {raw_path}")
    print(f"Saved grouped summary to {summary_path}")
    print(f"Saved statistical tests to {stats_path}")
    print("Done.")
    return raw_df


def build_experiment_runs(quick: bool = False) -> List[Dict[str, object]]:
    seeds = range(2) if quick else range(30)
    runs: List[Dict[str, object]] = []

    strategy_comparison = ["random", "greedy", "astar", "ga_global"]
    robot_scaling = ["greedy", "astar", "ga_global"]
    noise_sensitivity = ["greedy", "astar", "ga_global"]
    staff_density = ["greedy", "astar", "ga_global"]

    robot_counts = [1, 3] if quick else [1, 2, 3, 4]
    noise_levels = [0.0, 0.2] if quick else [0.0, 0.1, 0.2, 0.3]
    staff_counts = [4, 12] if quick else [4, 8, 12, 16]

    for strategy in strategy_comparison:
        for seed in seeds:
            runs.append(
                {
                    "experiment": "experiment_1_strategy_comparison",
                    "strategy": strategy,
                    "num_robots": 3,
                    "num_staff": 8,
                    "sensor_noise": 0.1,
                    "seed": seed,
                }
            )

    for strategy in robot_scaling:
        for num_robots in robot_counts:
            for seed in seeds:
                runs.append(
                    {
                        "experiment": "experiment_2_robot_scaling",
                        "strategy": strategy,
                        "num_robots": num_robots,
                        "num_staff": 8,
                        "sensor_noise": 0.1,
                        "seed": seed,
                    }
                )

    for strategy in noise_sensitivity:
        for sensor_noise in noise_levels:
            for seed in seeds:
                runs.append(
                    {
                        "experiment": "experiment_3_noise_sensitivity",
                        "strategy": strategy,
                        "num_robots": 3,
                        "num_staff": 8,
                        "sensor_noise": sensor_noise,
                        "seed": seed,
                    }
                )

    for strategy in staff_density:
        for num_staff in staff_counts:
            for seed in seeds:
                runs.append(
                    {
                        "experiment": "experiment_4_staff_density",
                        "strategy": strategy,
                        "num_robots": 3,
                        "num_staff": num_staff,
                        "sensor_noise": 0.1,
                        "seed": seed,
                    }
                )

    return runs


def summarize_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    group_columns = ["experiment", "strategy", "num_robots", "num_staff", "sensor_noise"]
    summary = raw_df.groupby(group_columns, dropna=False)[METRIC_COLUMNS].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(column).strip() for column in summary.columns]
    return summary.reset_index()


def run_statistical_tests(raw_df: pd.DataFrame) -> pd.DataFrame:
    try:
        from scipy.stats import kruskal, mannwhitneyu
    except ImportError:
        return pd.DataFrame(
            [
                {
                    "experiment": "all",
                    "metric": "all",
                    "test": "scipy_unavailable",
                    "group_a": "",
                    "group_b": "",
                    "statistic": None,
                    "p_value": None,
                }
            ]
        )

    rows: List[Dict[str, object]] = []

    for experiment, experiment_df in raw_df.groupby("experiment"):
        condition_columns = _condition_columns_for_experiment(experiment)
        for condition_values, condition_df in _iter_conditions(experiment_df, condition_columns):
            strategies = sorted(condition_df["strategy"].unique())
            if len(strategies) < 2:
                continue

            condition_label = _format_condition(condition_columns, condition_values)
            n_pairs = len(list(combinations(strategies, 2)))
            for metric in METRIC_COLUMNS:
                groups = [
                    condition_df.loc[condition_df["strategy"] == strategy, metric].dropna()
                    for strategy in strategies
                ]
                usable_groups = [group for group in groups if len(group) > 0]
                if len(usable_groups) < 2:
                    continue
                combined_values = pd.concat(usable_groups, ignore_index=True)
                if combined_values.nunique(dropna=True) <= 1:
                    rows.append(
                        {
                            "experiment": experiment,
                            "condition": condition_label,
                            "metric": metric,
                            "test": "kruskal_wallis",
                            "group_a": "all_strategies",
                            "group_b": "",
                            "statistic": None,
                            "p_value": None,
                            "note": "constant_data",
                        }
                    )
                    continue

                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        statistic, p_value = kruskal(*usable_groups)
                    rows.append(
                        {
                            "experiment": experiment,
                            "condition": condition_label,
                            "metric": metric,
                            "test": "kruskal_wallis",
                            "group_a": "all_strategies",
                            "group_b": "",
                            "statistic": float(statistic),
                            "p_value": float(p_value),
                        }
                    )
                except ValueError as error:
                    rows.append(
                        {
                            "experiment": experiment,
                            "condition": condition_label,
                            "metric": metric,
                            "test": "kruskal_wallis",
                            "group_a": "all_strategies",
                            "group_b": "",
                            "statistic": None,
                            "p_value": None,
                            "note": str(error),
                        }
                    )

                pairwise_results: List[tuple] = []
                for strategy_a, strategy_b in combinations(strategies, 2):
                    values_a = condition_df.loc[condition_df["strategy"] == strategy_a, metric].dropna()
                    values_b = condition_df.loc[condition_df["strategy"] == strategy_b, metric].dropna()
                    if len(values_a) == 0 or len(values_b) == 0:
                        continue
                    if pd.concat([values_a, values_b], ignore_index=True).nunique(dropna=True) <= 1:
                        rows.append(
                            {
                                "experiment": experiment,
                                "condition": condition_label,
                                "metric": metric,
                                "test": "mann_whitney_u",
                                "group_a": strategy_a,
                                "group_b": strategy_b,
                                "statistic": None,
                                "p_value": None,
                                "note": "constant_data",
                            }
                        )
                        continue
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            statistic, p_value = mannwhitneyu(values_a, values_b, alternative="two-sided")
                        pairwise_results.append((strategy_a, strategy_b, float(statistic), float(p_value)))
                    except ValueError as error:
                        rows.append(
                            {
                                "experiment": experiment,
                                "condition": condition_label,
                                "metric": metric,
                                "test": "mann_whitney_u",
                                "group_a": strategy_a,
                                "group_b": strategy_b,
                                "statistic": None,
                                "p_value": None,
                                "note": str(error),
                            }
                        )

                for strategy_a, strategy_b, statistic, p_value in pairwise_results:
                    adjusted_p = min(p_value * max(n_pairs, 1), 1.0)
                    rows.append(
                        {
                            "experiment": experiment,
                            "condition": condition_label,
                            "metric": metric,
                            "test": "mann_whitney_u",
                            "group_a": strategy_a,
                            "group_b": strategy_b,
                            "statistic": statistic,
                            "p_value": adjusted_p,
                            "p_value_raw": p_value,
                        }
                    )

    return pd.DataFrame(rows)


def _condition_columns_for_experiment(experiment: str) -> List[str]:
    if experiment == "experiment_2_robot_scaling":
        return ["num_robots", "num_staff", "sensor_noise"]
    if experiment == "experiment_3_noise_sensitivity":
        return ["num_robots", "num_staff", "sensor_noise"]
    if experiment == "experiment_4_staff_density":
        return ["num_robots", "num_staff", "sensor_noise"]
    return ["num_robots", "num_staff", "sensor_noise"]


def _iter_conditions(df: pd.DataFrame, columns: List[str]) -> Iterable[tuple]:
    if not columns:
        yield (), df
        return
    for values, group in df.groupby(columns, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        yield values, group


def _format_condition(columns: List[str], values: tuple) -> str:
    return ", ".join(f"{column}={value}" for column, value in zip(columns, values))
