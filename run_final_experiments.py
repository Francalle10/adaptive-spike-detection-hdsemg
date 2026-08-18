
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from detectors import (
    CALIBRATION_SECONDS,
    DetectorSettings,
    static_kmeans_detector,
    adaptive_threshold_detector,
    adaptive_kmeans_detector,
    score_detection,
)
from experiment_config import build_conditions, SWEEPS
from ipt_generator import (
    generate_dataset,
    save_dataset_json,
    dataset_filename,
)
from run_experiments import (
    aggregate_results,
    create_plots,
    make_seeds,
)


STATIC_SETTINGS = DetectorSettings(
    window_size=128,
    alpha=0.5,
    memory_weight=5,
    kmeans_n_init=20,
)

THRESHOLD_SETTINGS = DetectorSettings(
    window_size=128,
    alpha=0.5,
    memory_weight=5,
    kmeans_n_init=20,
)

KMEANS_SETTINGS = DetectorSettings(
    window_size=512,
    alpha=0.5,
    memory_weight=5,
    kmeans_n_init=20,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="final_thesis_results_corrected")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--base-seed", type=int, default=300001)
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return p.parse_args()


def evaluate_one(name, detector, settings, ipt, reference, fs):
    calibration_samples = int(CALIBRATION_SECONDS * fs)
    reference_test = reference[reference >= calibration_samples]

    t0 = time.perf_counter()
    result = detector(ipt, fs, settings)
    runtime = time.perf_counter() - t0

    detected = np.asarray(result["detected"], dtype=int)

    metrics = score_detection(
        reference_test,
        detected,
        settings.match_tolerance_samples,
    )

    return {
        "algorithm": name,
        **metrics,
        "reference_spikes": int(len(reference_test)),
        "detected_spikes": int(len(detected)),
        "runtime_s": float(runtime),
        "kmeans_fits": int(result.get("kmeans_fits", 0)),
        "initialization_failed": bool(
            result.get("initialization_failed", False)
        ),
        "window_size": int(settings.window_size),
        "alpha": float(settings.alpha),
        "memory_weight": int(settings.memory_weight),
        "kmeans_n_init": int(settings.kmeans_n_init),
    }


def run_one(task, output_dir_str, resume=True):
    output_dir = Path(output_dir_str)

    condition_id = task["condition_id"]
    sweep = task["sweep"]
    sweep_value = task["sweep_value"]
    seed = int(task["seed"])
    params = task["params"]

    dataset_path = (
        output_dir / "datasets" /
        dataset_filename(condition_id, seed, params)
    )
    result_path = (
        output_dir / "per_run" /
        f"{condition_id}__seed{seed}.json"
    )

    if resume and result_path.exists():
        with result_path.open("r") as f:
            return json.load(f)

    data = generate_dataset(params=params, seed=seed, full=False)
    save_dataset_json(data, dataset_path)

    ipt = np.asarray(data["combined_ipt"], dtype=np.float64)
    reference = np.asarray(data["ground_truth_samples"], dtype=int)
    fs = int(data["fs"])
    p = data["params"]
    stats = data.get("generator_statistics", {})

    results = [
        evaluate_one(
            "Static K-Means",
            static_kmeans_detector,
            STATIC_SETTINGS,
            ipt, reference, fs,
        ),
        evaluate_one(
            "Adaptive Threshold",
            adaptive_threshold_detector,
            THRESHOLD_SETTINGS,
            ipt, reference, fs,
        ),
        evaluate_one(
            "Adaptive K-Means",
            adaptive_kmeans_detector,
            KMEANS_SETTINGS,
            ipt, reference, fs,
        ),
    ]

    rows = []
    for result in results:
        rows.append({
            "condition_id": condition_id,
            "sweep": sweep,
            "sweep_value": sweep_value,
            "seed": seed,
            "dataset_file": str(dataset_path),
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
            **result,
        })

    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w") as f:
        json.dump(rows, f, indent=2)

    return rows


def main():
    args = parse_args()
    output_dir = Path(args.output)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "datasets").mkdir(exist_ok=True)
    (output_dir / "per_run").mkdir(exist_ok=True)

    conditions = build_conditions(args.duration)
    seeds = make_seeds(args.base_seed, args.n_seeds)

    tasks = []
    for condition in conditions:
        for seed in seeds:
            tasks.append({**condition, "seed": seed})

    manifest = {
        "purpose": "Final independent thesis evaluation",
        "development_seeds": [
            100001, 110008, 120015, 130022, 140029
        ],
        "final_seeds": seeds,
        "n_conditions": len(conditions),
        "n_datasets": len(tasks),
        "n_detector_evaluations": len(tasks) * 3,
        "duration_s": args.duration,
        "frozen_detector_settings": {
            "Static K-Means": {
                "calibration_seconds": 1.0,
                "peak_distance_ms": 20.0,
                "matching_tolerance_samples": 1,
            },
            "Adaptive Threshold": {
                "window_size_samples": 128,
                "window_duration_ms": 62.5,
                "alpha": 0.5,
                "memory_weight": 5,
            },
            "Adaptive K-Means": {
                "window_size_samples": 512,
                "window_duration_ms": 250.0,
                "memory_weight": 5,
            },
        },
        "sweeps": SWEEPS,
    }

    with (output_dir / "experiment_manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    print("=" * 78)
    print("FINAL INDEPENDENT THESIS EXPERIMENT")
    print("=" * 78)
    print("Conditions:", len(conditions))
    print("Seeds per condition:", len(seeds))
    print("Datasets:", len(tasks))
    print("Detector evaluations:", len(tasks) * 3)
    print("Adaptive Threshold: window=128, alpha=0.5")
    print("Adaptive K-Means: window=512")
    print("Output:", output_dir.resolve())
    print()

    all_rows = []

    if args.jobs == 1:
        for i, task in enumerate(tasks, 1):
            rows = run_one(task, str(output_dir), args.resume)
            all_rows.extend(rows)
            print(
                f"[{i:3d}/{len(tasks):3d}] "
                f"{task['condition_id']} seed={task['seed']}"
            )
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futures = {
                ex.submit(
                    run_one,
                    task,
                    str(output_dir),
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

    raw_df = pd.DataFrame(all_rows).sort_values(
        ["sweep", "condition_id", "seed", "algorithm"]
    ).reset_index(drop=True)

    raw_path = output_dir / "all_results.csv"
    raw_df.to_csv(raw_path, index=False)

    summary_df = aggregate_results(raw_df)
    summary_path = output_dir / "summary_results.csv"
    summary_df.to_csv(summary_path, index=False)

    create_plots(raw_df, summary_df, output_dir)

    print()
    print("=" * 78)
    print("FINAL EXPERIMENT COMPLETE")
    print("=" * 78)
    print("Rows:", len(raw_df))
    print("Raw results:", raw_path)
    print("Summary:", summary_path)
    print("Plots:", output_dir / "plots")


if __name__ == "__main__":
    main()
