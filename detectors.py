"""
Main algorithms:
1. Calibration-Based Static Two-Cluster K-Means
2. Memory-Weighted Adaptive Threshold
3. Windowed Memory-Weighted Adaptive Two-Cluster K-Means
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import find_peaks
from sklearn.cluster import KMeans


CALIBRATION_SECONDS = 1.0
PEAK_DISTANCE_MS = 20.0
MATCH_TOLERANCE_SAMPLES = 1


@dataclass(frozen=True)
class DetectorSettings:
    window_size: int = 128
    alpha: float = 0.5
    memory_weight: int = 5
    kmeans_n_init: int = 20
    peak_distance_ms: float = PEAK_DISTANCE_MS
    match_tolerance_samples: int = MATCH_TOLERANCE_SAMPLES


def _min_peak_distance(fs: int, peak_distance_ms: float) -> int:
    return max(1, int(round((peak_distance_ms / 1000.0) * fs)))


def _test_candidate_peaks(
    ipt: np.ndarray,
    fs: int,
    settings: DetectorSettings,
) -> tuple[np.ndarray, np.ndarray]:
    
    calibration_samples = int(CALIBRATION_SECONDS * fs)
    test_signal = np.asarray(
        ipt[calibration_samples:], dtype=np.float64
    )

    candidate_local, _ = find_peaks(
        test_signal,
        distance=_min_peak_distance(fs, settings.peak_distance_ms),
    )
    candidate_global = candidate_local + calibration_samples
    candidate_amplitudes = np.asarray(
        ipt[candidate_global], dtype=np.float64
    )

    return (
        np.asarray(candidate_global, dtype=int),
        candidate_amplitudes,
    )


def match_spikes(
    reference: np.ndarray,
    detected: np.ndarray,
    tolerance: int,
) -> tuple[int, int, int]:
    reference = np.asarray(reference, dtype=int)
    detected = np.asarray(detected, dtype=int)

    used_detected = np.zeros(len(detected), dtype=bool)
    tp = 0

    for ref in reference:
        possible = np.where(
            (np.abs(detected - ref) <= tolerance)
            & (~used_detected)
        )[0]

        if len(possible) > 0:
            distances = np.abs(detected[possible] - ref)
            best = possible[np.argmin(distances)]
            used_detected[best] = True
            tp += 1

    fn = len(reference) - tp
    fp = len(detected) - tp
    return int(tp), int(fp), int(fn)


def score_detection(
    reference: np.ndarray,
    detected: np.ndarray,
    tolerance: int,
) -> dict[str, float | int]:
    tp, fp, fn = match_spikes(reference, detected, tolerance)

    roa = tp / (tp + fp + fn) if (tp + fp + fn) else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "RoA": float(roa),
        "Sensitivity": float(sensitivity),
        "Precision": float(precision),
    }


def initialise_centroids(
    ipt: np.ndarray,
    fs: int,
    settings: DetectorSettings,
) -> tuple[float, float] | None:
    calibration_samples = int(CALIBRATION_SECONDS * fs)
    calibration_signal = np.asarray(
        ipt[:calibration_samples], dtype=np.float64
    )

    candidate_idx, _ = find_peaks(
        calibration_signal,
        distance=_min_peak_distance(fs, settings.peak_distance_ms),
    )

    candidate_amplitudes = calibration_signal[candidate_idx]

    if len(candidate_amplitudes) < 2:
        return None

    if np.allclose(candidate_amplitudes, candidate_amplitudes[0]):
        return None

    model = KMeans(
        n_clusters=2,
        n_init=settings.kmeans_n_init,
        random_state=0,
    )
    model.fit(candidate_amplitudes.reshape(-1, 1))
    centers = np.sort(model.cluster_centers_.flatten())

    return float(centers[0]), float(centers[1])


def static_kmeans_detector(
    ipt: np.ndarray,
    fs: int,
    settings: DetectorSettings,
) -> dict[str, Any]:
    """
    Fit k=2 during the first 1 s only, then freeze both centroids
    """
    initial = initialise_centroids(ipt, fs, settings)

    if initial is None:
        return {
            "detected": np.array([], dtype=int),
            "kmeans_fits": 0,
            "initialization_failed": True,
        }

    baseline_centroid, spike_centroid = initial

    candidate_global, candidate_amplitudes = _test_candidate_peaks(
        ipt, fs, settings
    )

    distance_to_baseline = np.abs(
        candidate_amplitudes - baseline_centroid
    )
    distance_to_spike = np.abs(
        candidate_amplitudes - spike_centroid
    )

    detected = candidate_global[
        distance_to_spike < distance_to_baseline
    ]

    return {
        "detected": np.asarray(detected, dtype=int),
        "kmeans_fits": 1,
        "initialization_failed": False,
        "number_global_candidates": int(len(candidate_global)),
        "initial_baseline": baseline_centroid,
        "initial_spike": spike_centroid,
        "final_baseline": baseline_centroid,
        "final_spike": spike_centroid,
    }


def adaptive_threshold_detector(
    ipt: np.ndarray,
    fs: int,
    settings: DetectorSettings,
) -> dict[str, Any]:
    initial = initialise_centroids(ipt, fs, settings)

    if initial is None:
        return {
            "detected": np.array([], dtype=int),
            "kmeans_fits": 0,
            "initialization_failed": True,
        }

    baseline_level, spike_level = initial
    initial_baseline = baseline_level
    initial_spike = spike_level

    calibration_samples = int(CALIBRATION_SECONDS * fs)


    candidate_global, candidate_amplitudes_all = _test_candidate_peaks(
        ipt, fs, settings
    )

    detected_spikes: list[int] = []
    number_windows = 0
    number_windows_with_candidates = 0

    for start in range(
        calibration_samples,
        len(ipt),
        settings.window_size,
    ):
        end = min(start + settings.window_size, len(ipt))
        number_windows += 1

        in_window = (candidate_global >= start) & (candidate_global < end)
        window_candidate_global = candidate_global[in_window]

        threshold = baseline_level + settings.alpha * (
            spike_level - baseline_level
        )

        if len(window_candidate_global) == 0:
            continue

        number_windows_with_candidates += 1
        candidate_amplitudes = candidate_amplitudes_all[in_window]

        spike_mask = candidate_amplitudes > threshold
        baseline_mask = ~spike_mask

        detected_spikes.extend(
            window_candidate_global[spike_mask].tolist()
        )

        baseline_candidates = candidate_amplitudes[baseline_mask]
        n_baseline = len(baseline_candidates)

        if n_baseline > 0:
            current_baseline_mean = float(
                np.mean(baseline_candidates)
            )
            baseline_level = (
                settings.memory_weight * baseline_level
                + n_baseline * current_baseline_mean
            ) / (settings.memory_weight + n_baseline)

        spike_candidates = candidate_amplitudes[spike_mask]
        n_spikes = len(spike_candidates)

        if n_spikes > 0:
            current_spike_mean = float(np.mean(spike_candidates))
            spike_level = (
                settings.memory_weight * spike_level
                + n_spikes * current_spike_mean
            ) / (settings.memory_weight + n_spikes)

        if baseline_level >= spike_level:
            midpoint = (baseline_level + spike_level) / 2.0
            baseline_level = midpoint - 1e-12
            spike_level = midpoint + 1e-12

    return {
        "detected": np.asarray(detected_spikes, dtype=int),
        "kmeans_fits": 1,
        "initialization_failed": False,
        "number_windows": number_windows,
        "number_windows_with_candidates": number_windows_with_candidates,
        "number_global_candidates": int(len(candidate_global)),
        "initial_baseline": initial_baseline,
        "initial_spike": initial_spike,
        "final_baseline": baseline_level,
        "final_spike": spike_level,
    }


def adaptive_kmeans_detector(
    ipt: np.ndarray,
    fs: int,
    settings: DetectorSettings,
) -> dict[str, Any]:
    initial = initialise_centroids(ipt, fs, settings)

    if initial is None:
        return {
            "detected": np.array([], dtype=int),
            "kmeans_fits": 0,
            "initialization_failed": True,
        }

    baseline_centroid, spike_centroid = initial
    initial_baseline = baseline_centroid
    initial_spike = spike_centroid

    calibration_samples = int(CALIBRATION_SECONDS * fs)

    candidate_global, candidate_amplitudes_all = _test_candidate_peaks(
        ipt, fs, settings
    )

    detected_spikes: list[int] = []
    local_kmeans_fits = 0
    number_windows = 0
    number_windows_with_candidates = 0

    for start in range(
        calibration_samples,
        len(ipt),
        settings.window_size,
    ):
        end = min(start + settings.window_size, len(ipt))
        number_windows += 1

        in_window = (candidate_global >= start) & (candidate_global < end)
        window_candidate_global = candidate_global[in_window]

        if len(window_candidate_global) == 0:
            continue

        number_windows_with_candidates += 1
        candidate_amplitudes = candidate_amplitudes_all[in_window]

        if (
            len(candidate_amplitudes) >= 2
            and not np.allclose(
                candidate_amplitudes,
                candidate_amplitudes[0],
            )
        ):
            model = KMeans(
                n_clusters=2,
                n_init=settings.kmeans_n_init,
                random_state=0,
            )

            local_labels = model.fit_predict(
                candidate_amplitudes.reshape(-1, 1)
            )
            local_kmeans_fits += 1

            local_centers = model.cluster_centers_.flatten()
            local_baseline_cluster = int(np.argmin(local_centers))
            local_spike_cluster = int(np.argmax(local_centers))

            local_baseline_centroid = float(
                local_centers[local_baseline_cluster]
            )
            local_spike_centroid = float(
                local_centers[local_spike_cluster]
            )

            
            w2 = int(
                np.sum(local_labels == local_spike_cluster)
            )

            if w2 > 0:
                baseline_centroid = (
                    settings.memory_weight * baseline_centroid
                    + w2 * local_baseline_centroid
                ) / (settings.memory_weight + w2)

                spike_centroid = (
                    settings.memory_weight * spike_centroid
                    + w2 * local_spike_centroid
                ) / (settings.memory_weight + w2)

        distance_to_baseline = np.abs(
            candidate_amplitudes - baseline_centroid
        )
        distance_to_spike = np.abs(
            candidate_amplitudes - spike_centroid
        )

        spike_mask = distance_to_spike < distance_to_baseline

        detected_spikes.extend(
            window_candidate_global[spike_mask].tolist()
        )

    return {
        "detected": np.asarray(detected_spikes, dtype=int),
        "kmeans_fits": 1 + local_kmeans_fits,
        "initialization_failed": False,
        "local_kmeans_fits": local_kmeans_fits,
        "number_windows": number_windows,
        "number_windows_with_candidates": number_windows_with_candidates,
        "number_global_candidates": int(len(candidate_global)),
        "initial_baseline": initial_baseline,
        "initial_spike": initial_spike,
        "final_baseline": baseline_centroid,
        "final_spike": spike_centroid,
    }


ALGORITHMS = {
    "Static K-Means": static_kmeans_detector,
    "Adaptive Threshold": adaptive_threshold_detector,
    "Adaptive K-Means": adaptive_kmeans_detector,
}


def evaluate_all(
    ipt: np.ndarray,
    reference: np.ndarray,
    fs: int,
    settings: DetectorSettings,
) -> list[dict[str, Any]]:
    calibration_samples = int(CALIBRATION_SECONDS * fs)
    reference_test = np.asarray(
        reference[reference >= calibration_samples],
        dtype=int,
    )

    rows: list[dict[str, Any]] = []

    for algorithm_name, detector in ALGORITHMS.items():
        start = time.perf_counter()
        result = detector(ipt, fs, settings)
        runtime = time.perf_counter() - start

        detected = np.asarray(result["detected"], dtype=int)
        metrics = score_detection(
            reference_test,
            detected,
            settings.match_tolerance_samples,
        )

        rows.append(
            {
                "algorithm": algorithm_name,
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
        )

    return rows
