"""
One-command thesis experiment runner.

Default design:
  - 20 unique controlled conditions
  - 5 deterministic seeds per condition
  - 100 generated datasets
  - 3 detectors per dataset
  - 300 detector evaluations
  - compact JSON saved for each generated dataset
  - raw and aggregated CSV outputs
  - automatic thesis plots

"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from detectors import DetectorSettings, evaluate_all
from experiment_config import SWEEPS, build_conditions, condition_manifest
from ipt_generator import (
    SimulatorParams,
    dataset_filename,
    generate_dataset,
    save_dataset_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        default="thesis_results",
        help="Output directory.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Dataset duration in seconds.",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Number of independent seeds per condition.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=100001,
        help="First deterministic seed.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel worker processes.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=128,
        help="Window size for adaptive detectors.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Adaptive-threshold alpha.",
    )
    parser.add_argument(
        "--memory-weight",
        type=int,
        default=5,
        help="Memory weight for adaptive algorithms.",
    )
    parser.add_argument(
        "--kmeans-n-init",
        type=int,
        default=20,
        help="scikit-learn KMeans n_init.",
    )
    parser.add_argument(
        "--save-json",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save each generated dataset as JSON.",
    )
    parser.add_argument(
        "--full-json",
        action="store_true",
        help=(
            "Save per-MU IPTs/background/firing trains too. "
            "This can use much more disk space."
        ),
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse completed per-run result files.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Smoke test: baseline + two SNR conditions, one seed, "
            "short duration."
        ),
    )

    return parser.parse_args()


def make_seeds(base_seed: int, n: int) -> list[int]:
    if n <= 0:
        raise ValueError("--n-seeds must be positive")

    # Deterministic, well-separated positive 32-bit seeds.
    return [
        int((base_seed + i * 10007) & 0xFFFFFFFF) or 1
        for i in range(n)
    ]


def task_name(condition_id: str, seed: int) -> str:
    return f"{condition_id}__seed{seed}"


def _task_paths(
    output_dir: Path,
    condition_id: str,
    seed: int,
    params: SimulatorParams,
) -> tuple[Path, Path]:
    dataset_path = output_dir / "datasets" / dataset_filename(
        condition_id,
        seed,
        params,
    )
    result_path = output_dir / "per_run" / (
        f"{task_name(condition_id, seed)}.json"
    )
    return dataset_path, result_path


def run_one(
    task: dict[str, Any],
    output_dir_str: str,
    detector_settings_dict: dict[str, Any],
    save_json: bool,
    full_json: bool,
    resume: bool,
) -> list[dict[str, Any]]:
    output_dir = Path(output_dir_str)

    condition_id = task["condition_id"]
    sweep = task["sweep"]
    sweep_value = task["sweep_value"]
    seed = int(task["seed"])
    params: SimulatorParams = task["params"]

    dataset_path, result_path = _task_paths(
        output_dir,
        condition_id,
        seed,
        params,
    )

    if resume and result_path.exists():
        with result_path.open("r") as f:
            return json.load(f)

    data = generate_dataset(
        params=params,
        seed=seed,
        full=full_json,
    )

    if save_json:
        save_dataset_json(data, dataset_path)

    ipt = np.asarray(data["combined_ipt"], dtype=np.float64)
    reference = np.asarray(
        data["ground_truth_samples"],
        dtype=int,
    )
    fs = int(data["fs"])

    settings = DetectorSettings(**detector_settings_dict)
    detector_rows = evaluate_all(
        ipt=ipt,
        reference=reference,
        fs=fs,
        settings=settings,
    )

    stats = data.get("generator_statistics", {})
    p = data["params"]

    rows: list[dict[str, Any]] = []

    for row in detector_rows:
        rows.append(
            {
                "condition_id": condition_id,
                "sweep": sweep,
                "sweep_value": sweep_value,
                "seed": seed,
                "dataset_file": (
                    str(dataset_path)
                    if save_json
                    else ""
                ),
                "duration_s": float(data["duration_s"]),
                "fs": fs,
                "n_motor_units": int(data["n_motor_units"]),
                "amp": float(p["amp"]),
                "vel": float(p["vel"]),
                "profile": p["profile"],
                "rate_amp": float(p["rate_amp"]),
                "rate_vel": float(p["rate_vel"]),
                "rate_profile": p["rate_profile"],
                "snr_db_parameter": float(p["snr"]),
                "spike_sigma_ms": float(p["sig"]),
                "peak_jitter": float(p["jit"]),
                "interference_scale": float(p["mu2"]),
                "realized_combined_to_background_power_db": float(
                    stats.get(
                        "realized_combined_to_background_power_db",
                        float("nan"),
                    )
                ),
                "realized_target_sinr_db": float(
                    stats.get(
                        "realized_target_sinr_db",
                        float("nan"),
                    )
                ),
                **row,
            }
        )

    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w") as f:
        json.dump(rows, f, indent=2)

    return rows


def expand_baseline_for_sweeps(df: pd.DataFrame) -> pd.DataFrame:
    baseline = df[df["sweep"] == "baseline"].copy()
    nonbaseline = df[df["sweep"] != "baseline"].copy()

    expanded_parts = [nonbaseline]

    baseline_x = {
        "snr_db": 6,
        "n_motor_units": 10,
        "interference_scale": 0.10,
        "peak_jitter": 0.15,
        "movement_profile": "sine",
    }

    for sweep_name, value in baseline_x.items():
        copy = baseline.copy()
        copy["sweep"] = sweep_name
        copy["sweep_value"] = value
        expanded_parts.append(copy)

    return pd.concat(expanded_parts, ignore_index=True)


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    expanded = expand_baseline_for_sweeps(df)

    metrics = [
        "RoA",
        "Sensitivity",
        "Precision",
        "runtime_s",
        "kmeans_fits",
        "TP",
        "FP",
        "FN",
        "realized_combined_to_background_power_db",
        "realized_target_sinr_db",
    ]

    grouped = (
        expanded
        .groupby(
            ["sweep", "sweep_value", "algorithm"],
            dropna=False,
            sort=False,
        )[metrics]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    grouped.columns = [
        "_".join(
            [str(x) for x in col if str(x) != ""]
        )
        if isinstance(col, tuple)
        else str(col)
        for col in grouped.columns
    ]

    return grouped


def save_manifest(
    output_dir: Path,
    duration: float,
    seeds: list[int],
    detector_settings: DetectorSettings,
) -> None:
    manifest = {
        "design": (
            "One-factor-at-a-time controlled synthetic IPT experiment"
        ),
        "duration_s": duration,
        "seeds": seeds,
        "detector_settings": asdict(detector_settings),
        "sweeps": SWEEPS,
        "conditions": condition_manifest(duration),
        "important_notes": [
            (
                "The simulator's `snr` control sets background-noise scale "
                "as 10^(-snr/20)*0.35; it is not guaranteed to equal the "
                "realized power SNR. The pipeline therefore also records "
                "realized power ratios."
            ),
            (
                "All three algorithms are evaluated on the exact same "
                "combined_ipt and ground_truth_samples for each seed/condition."
            ),
            (
                "Matching tolerance is 1 sample and calibration is the "
                "first 1 second."
            ),
        ],
    }

    with (output_dir / "experiment_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)


def create_plots(
    raw_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_dir: Path,
) -> None:
   
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    expanded = expand_baseline_for_sweeps(raw_df)

    sweep_order = [
        "snr_db",
        "n_motor_units",
        "interference_scale",
        "peak_jitter",
        "movement_profile",
    ]

    metric_specs = [
        ("RoA", "Rate of Agreement", 100.0),
        ("Sensitivity", "Sensitivity", 100.0),
        ("Precision", "Precision", 100.0),
    ]

    for sweep in sweep_order:
        sub = expanded[expanded["sweep"] == sweep].copy()
        if sub.empty:
            continue

        for metric, ylabel, scale in metric_specs:
            plt.figure(figsize=(7.5, 4.8))

            for algorithm in sub["algorithm"].drop_duplicates():
                a = sub[sub["algorithm"] == algorithm].copy()

                if sweep == "movement_profile":
                    order = ["isometric", "sine", "triangle", "fast"]
                    means = []
                    stds = []
                    xs = []

                    for x in order:
                        vals = a[
                            a["sweep_value"].astype(str) == str(x)
                        ][metric].astype(float) * scale
                        if len(vals):
                            xs.append(x)
                            means.append(float(vals.mean()))
                            stds.append(float(vals.std(ddof=1)))

                    plt.errorbar(
                        xs,
                        means,
                        yerr=stds,
                        marker="o",
                        capsize=3,
                        label=algorithm,
                    )
                else:
                    a["x_numeric"] = pd.to_numeric(
                        a["sweep_value"]
                    )
                    g = (
                        a.groupby("x_numeric")[metric]
                        .agg(["mean", "std"])
                        .reset_index()
                        .sort_values("x_numeric")
                    )

                    plt.errorbar(
                        g["x_numeric"],
                        g["mean"] * scale,
                        yerr=g["std"] * scale,
                        marker="o",
                        capsize=3,
                        label=algorithm,
                    )

            plt.xlabel(sweep.replace("_", " "))
            plt.ylabel(f"{ylabel} (%)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                plot_dir / f"{metric.lower()}_vs_{sweep}.png",
                dpi=220,
            )
            plt.close()

    # Computational-cost overview
    plt.figure(figsize=(7.5, 4.8))
    algo_runtime = (
        raw_df.groupby("algorithm")["runtime_s"]
        .mean()
        .sort_values()
    )
    algo_runtime.plot(kind="bar")
    plt.ylabel("Mean runtime per dataset (s)")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(
        plot_dir / "mean_runtime_by_algorithm.png",
        dpi=220,
    )
    plt.close()

    plt.figure(figsize=(7.5, 4.8))
    algo_fits = (
        raw_df.groupby("algorithm")["kmeans_fits"]
        .mean()
        .sort_values()
    )
    algo_fits.plot(kind="bar")
    plt.ylabel("Mean K-means fits per dataset")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(
        plot_dir / "mean_kmeans_fits_by_algorithm.png",
        dpi=220,
    )
    plt.close()


def main() -> None:
    args = parse_args()

    if args.jobs <= 0:
        raise ValueError("--jobs must be >= 1")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "datasets").mkdir(exist_ok=True)
    (output_dir / "per_run").mkdir(exist_ok=True)

    duration = float(args.duration)
    n_seeds = int(args.n_seeds)

    conditions = build_conditions(duration)

    if args.quick:
        # Baseline plus low/high SNR smoke-test conditions
        wanted = {
            "baseline",
            "snr_db__snr_neg6",
            "snr_db__snr_20",
        }
        conditions = [
            c for c in conditions
            if c["condition_id"] in wanted
        ]
        duration = min(duration, 5.0)

        # Rebuild selected conditions at the shorter duration
        all_quick = build_conditions(duration)
        conditions = [
            c for c in all_quick
            if c["condition_id"] in wanted
        ]
        n_seeds = 1

    seeds = make_seeds(args.base_seed, n_seeds)

    detector_settings = DetectorSettings(
        window_size=args.window_size,
        alpha=args.alpha,
        memory_weight=args.memory_weight,
        kmeans_n_init=args.kmeans_n_init,
    )

    save_manifest(
        output_dir,
        duration,
        seeds,
        detector_settings,
    )

    tasks = []
    for condition in conditions:
        for seed in seeds:
            tasks.append(
                {
                    **condition,
                    "seed": seed,
                }
            )

    print("=" * 78)
    print("THESIS IPT EXPERIMENT PIPELINE")
    print("=" * 78)
    print("Unique conditions:", len(conditions))
    print("Seeds per condition:", len(seeds))
    print("Datasets:", len(tasks))
    print("Algorithms per dataset: 3")
    print("Detector evaluations:", len(tasks) * 3)
    print("Output:", output_dir.resolve())
    print()

    settings_dict = asdict(detector_settings)
    all_rows: list[dict[str, Any]] = []

    if args.jobs == 1:
        for i, task in enumerate(tasks, start=1):
            print(
                f"[{i:3d}/{len(tasks):3d}] "
                f"{task['condition_id']} seed={task['seed']}"
            )
            rows = run_one(
                task,
                str(output_dir),
                settings_dict,
                args.save_json,
                args.full_json,
                args.resume,
            )
            all_rows.extend(rows)
    else:
        with ProcessPoolExecutor(
            max_workers=args.jobs
        ) as executor:
            futures = {
                executor.submit(
                    run_one,
                    task,
                    str(output_dir),
                    settings_dict,
                    args.save_json,
                    args.full_json,
                    args.resume,
                ): task
                for task in tasks
            }

            done = 0
            for future in as_completed(futures):
                task = futures[future]
                rows = future.result()
                all_rows.extend(rows)
                done += 1
                print(
                    f"[{done:3d}/{len(tasks):3d}] "
                    f"{task['condition_id']} seed={task['seed']}"
                )

    raw_df = pd.DataFrame(all_rows)

    raw_df = raw_df.sort_values(
        ["sweep", "condition_id", "seed", "algorithm"]
    ).reset_index(drop=True)

    raw_csv = output_dir / "all_results.csv"
    raw_df.to_csv(raw_csv, index=False)

    summary_df = aggregate_results(raw_df)
    summary_csv = output_dir / "summary_results.csv"
    summary_df.to_csv(summary_csv, index=False)

    create_plots(raw_df, summary_df, output_dir)

    print()
    print("=" * 78)
    print("COMPLETE")
    print("=" * 78)
    print("Raw results:", raw_csv)
    print("Summary:", summary_csv)
    print("Plots:", output_dir / "plots")
    if args.save_json:
        print("Datasets:", output_dir / "datasets")


if __name__ == "__main__":
    main()
