"""
Python reproduction of the IPT generator used by the simulator

The generator keeps the same core equations and the same style and random number generation so that experiments are reproducible from an explicit seed.

Batch JSON files can be saved in:
  - compact mode: only the fields needed by the Python detectors
  - full mode: also stores per-MU IPTs, background noise, and all firing trains
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np


FS = 2048
CALIBRATION_SECONDS = 1.0
ROM_MAX = 80.0
RATE_BASE = 7.0
RATE_PEAK = 25.0


@dataclass(frozen=True)
class SimulatorParams:
    amp: float = 40.0
    vel: float = 120.0
    profile: str = "sine"

    rate_amp: float = 40.0
    rate_vel: float = 120.0
    rate_profile: str = "sine"

    nmu: int = 10
    snr: float = 6.0
    sig: float = 1.2
    jit: float = 0.15
    mu2: float = 0.10

    
    win: int = 128
    alpha: float = 0.5
    mem: int = 5
    delta: float = 0.02
    lam: float = 0.5

    dur: float = 30.0


class JSLcg:
    

    def __init__(self, seed: int):
        if seed <= 0:
            raise ValueError("seed must be a positive integer")
        self.state = int(seed) & 0xFFFFFFFF

    def random(self) -> float:
        self.state = (
            self.state * 1664525 + 1013904223
        ) & 0xFFFFFFFF
        return self.state / 4294967296.0

    def gaussian(self) -> float:
        u = 0.0
        v = 0.0
        while u == 0.0:
            u = self.random()
        while v == 0.0:
            v = self.random()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)

    def exponential(self, rate_hz: float) -> float:
        if rate_hz <= 0:
            raise ValueError("rate_hz must be positive")
        return -math.log(max(1e-9, self.random())) / rate_hz


def osc(t: float, amp: float, vel: float, profile: str) -> float:
    period = max(0.2, 2.0 * (2.0 * amp) / max(vel, 1e-6))
    ph = (t % period) / period

    if profile == "sine":
        return -amp * 0.5 * (1.0 - math.cos(2.0 * math.pi * ph))
    if profile == "triangle":
        return -amp * (2.0 * ph if ph < 0.5 else 2.0 - 2.0 * ph)
    if profile == "fast":
        return -amp * 0.5 * (1.0 - math.cos(2.0 * math.pi * ph * 3.0))

    # The browser uses the default branch for "isometric".
    return 0.0


def angle(t: float, p: SimulatorParams) -> float:
    return osc(t, p.amp, p.vel, p.profile)


def drive(t: float, p: SimulatorParams) -> float:
    return min(1.0, abs(angle(t, p)) / ROM_MAX)


def rate_drive(t: float, p: SimulatorParams) -> float:
    return min(
        1.0,
        abs(osc(t, p.rate_amp, p.rate_vel, p.rate_profile)) / ROM_MAX,
    )


def firing_rate(t: float, p: SimulatorParams) -> float:
    return RATE_BASE + (RATE_PEAK - RATE_BASE) * rate_drive(t, p)


def amplitude_envelope(t: float, p: SimulatorParams) -> float:
    return 0.6 + 0.9 * drive(t, p)


def _safe_power_db(numerator_power: float, denominator_power: float) -> float:
    if denominator_power <= 0:
        return float("inf")
    if numerator_power <= 0:
        return float("-inf")
    return 10.0 * math.log10(numerator_power / denominator_power)


def generate_dataset(
    params: SimulatorParams,
    seed: int,
    full: bool = False,
) -> dict[str, Any]:
    
    rng = JSLcg(seed)

    total = float(params.dur)
    n_samples = int(round(total * FS))
    sigma_samples = params.sig / 1000.0 * FS
    half = int(math.ceil(sigma_samples * 4.0))
    nmu = max(1, int(params.nmu))
    refractory_s = 0.02

    combined = np.zeros(n_samples, dtype=np.float32)

    # Temporary components are retained to calculate realized power ratios.
    target_component = np.zeros(n_samples, dtype=np.float32)
    interference_component = np.zeros(n_samples, dtype=np.float32)

    per_mu_ipts = (
        [np.zeros(n_samples, dtype=np.float32) for _ in range(nmu)]
        if full
        else None
    )

    firing_samples: list[list[int]] = []

    for mu in range(nmu):
        is_target = mu == 0

        if is_target:
            mu_scale = 1.0
            rate_scale = 1.0
            phase = 0.0
        else:
            mu_scale = params.mu2 * (0.6 + 0.8 * rng.random())
            rate_scale = 0.7 + 0.6 * rng.random()
            phase = rng.random() * 0.5

        spikes: list[int] = []
        t = phase

        while t < total:
            isi = max(
                refractory_s,
                rng.exponential(firing_rate(t, params) * rate_scale),
            )
            t += isi
            if t >= total:
                break

            idx = int(round(t * FS))
            if 1 < idx < n_samples - 1:
                spikes.append(idx)

        for idx in spikes:
            env = amplitude_envelope(idx / FS, params)
            amp = mu_scale * env * (1.0 + params.jit * rng.gaussian())
            if amp < 0.02:
                amp = 0.02

            lo = max(0, idx - half)
            hi = min(n_samples, idx + half + 1)

            for j in range(lo, hi):
                k = j - idx
                value = amp * math.exp(
                    -(k * k) / (2.0 * sigma_samples * sigma_samples)
                )

                # Float32Array semantics: assignment rounds after each addition.
                combined[j] = np.float32(float(combined[j]) + value)

                if is_target:
                    target_component[j] = np.float32(
                        float(target_component[j]) + value
                    )
                else:
                    interference_component[j] = np.float32(
                        float(interference_component[j]) + value
                    )

                if per_mu_ipts is not None:
                    arr = per_mu_ipts[mu]
                    arr[j] = np.float32(float(arr[j]) + value)

        firing_samples.append(spikes)

    background_noise = (
        np.zeros(n_samples, dtype=np.float32) if full else None
    )
    noise_for_stats = np.zeros(n_samples, dtype=np.float32)

    noise_scale = math.pow(10.0, -params.snr / 20.0) * 0.35

    for i in range(n_samples):
        value = noise_scale * abs(rng.gaussian())
        value32 = np.float32(value)

        noise_for_stats[i] = value32
        if background_noise is not None:
            background_noise[i] = value32

        combined[i] = np.float32(float(combined[i]) + float(value32))

    ground_truth = [
        int(i)
        for i in firing_samples[0]
        if i > int(CALIBRATION_SECONDS * FS)
    ]

    signal_component = target_component.astype(np.float64) + interference_component.astype(np.float64)
    noise64 = noise_for_stats.astype(np.float64)
    target64 = target_component.astype(np.float64)
    interference_plus_noise = interference_component.astype(np.float64) + noise64

    signal_power = float(np.mean(signal_component ** 2))
    noise_power = float(np.mean(noise64 ** 2))
    target_power = float(np.mean(target64 ** 2))
    interference_noise_power = float(np.mean(interference_plus_noise ** 2))

    realized_combined_to_background_db = _safe_power_db(
        signal_power, noise_power
    )
    realized_target_sinr_db = _safe_power_db(
        target_power, interference_noise_power
    )

    params_dict = asdict(params)
    params_dict["nmu"] = nmu
    params_dict["dur"] = total

    data: dict[str, Any] = {
        "format": (
            "joint_ipt_simulator_v2_python_full"
            if full
            else "joint_ipt_simulator_v2_python_compact"
        ),
        "fs": FS,
        "duration_s": total,
        "n_samples": n_samples,
        "n_motor_units": nmu,
        "target_mu": 1,
        "seed": int(seed),
        "params": params_dict,
        "combined_ipt": combined.tolist(),
        "ground_truth_samples": ground_truth,
        "generator_statistics": {
            "noise_scale_parameter": float(noise_scale),
            "realized_combined_to_background_power_db": float(
                realized_combined_to_background_db
            ),
            "realized_target_sinr_db": float(realized_target_sinr_db),
            "target_spike_count_total": len(firing_samples[0]),
            "target_spike_count_after_calibration": len(ground_truth),
        },
        "note": (
            "Python batch reproduction of the Joint IPT Simulator. "
            "combined_ipt is the detector input; ground_truth_samples is "
            "the target MU (#1) reference after the 1 s calibration interval."
        ),
    }

    if full:
        data["ipts"] = [arr.tolist() for arr in per_mu_ipts or []]
        data["background_noise"] = (
            background_noise.tolist()
            if background_noise is not None
            else []
        )
        data["firing_samples"] = firing_samples

    return data


def save_dataset_json(data: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(data, f, separators=(",", ":"))

    return path


def dataset_filename(
    condition_id: str,
    seed: int,
    params: SimulatorParams,
) -> str:
    clean = condition_id.replace("/", "_").replace(" ", "_")
    return (
        f"{clean}__{params.nmu}mu__{params.dur:g}s__seed{seed}.json"
    )


if __name__ == "__main__":
    # Small direct-use example.
    p = SimulatorParams()
    out = generate_dataset(p, seed=1001, full=False)
    filename = dataset_filename("baseline", 1001, p)
    save_dataset_json(out, filename)
    print(filename)
