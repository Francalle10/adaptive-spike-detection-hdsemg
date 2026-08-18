"""
Controlled one-factor-at-a-time experiment matrix for the thesis

Baseline matches the simulator's default generation settings, except duration
is set by the experiment runner which is 30 s by default
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from ipt_generator import SimulatorParams


BASELINE = SimulatorParams(
    amp=40,
    vel=120,
    profile="sine",
    rate_amp=40,
    rate_vel=120,
    rate_profile="sine",
    nmu=10,
    snr=6,
    sig=1.2,
    jit=0.15,
    mu2=0.10,
    win=128,
    alpha=0.5,
    mem=5,
    delta=0.02,
    lam=0.5,
    dur=30,
)


# Final plotted values include the baseline value

SWEEPS = {
    "snr_db": {
        "parameter": "snr",
        "values": [-6, 0, 6, 12, 20],
        "baseline": 6,
    },
    "n_motor_units": {
        "parameter": "nmu",
        "values": [1, 5, 10, 20, 50],
        "baseline": 10,
    },
    "interference_scale": {
        "parameter": "mu2",
        "values": [0.00, 0.05, 0.10, 0.20, 0.30],
        "baseline": 0.10,
    },
    "peak_jitter": {
        "parameter": "jit",
        "values": [0.00, 0.10, 0.15, 0.20, 0.30],
        "baseline": 0.15,
    },
    "movement_profile": {
        "parameter": "profile",
        "values": ["isometric", "sine", "triangle", "fast"],
        "baseline": "sine",
    },
}


def _value_label(value: Any) -> str:
    if isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    return text.replace("-", "neg").replace(".", "p")


def build_conditions(duration_s: float = 30.0) -> list[dict[str, Any]]:
    """
    Return unique generation conditions.

    The baseline is generated once. Each sweep contains only non-baseline
    values. The analysis stage reuses the baseline result at the baseline
    x-position for every sweep
    """
    baseline = replace(BASELINE, dur=float(duration_s))
    conditions: list[dict[str, Any]] = [
        {
            "condition_id": "baseline",
            "sweep": "baseline",
            "sweep_value": "baseline",
            "params": baseline,
        }
    ]

    for sweep_name, spec in SWEEPS.items():
        parameter = spec["parameter"]
        baseline_value = spec["baseline"]

        for value in spec["values"]:
            if value == baseline_value:
                continue

            params = replace(
                baseline,
                **{parameter: value},
            )

            conditions.append(
                {
                    "condition_id": (
                        f"{sweep_name}__{parameter}_{_value_label(value)}"
                    ),
                    "sweep": sweep_name,
                    "sweep_value": value,
                    "params": params,
                }
            )

    return conditions


def condition_manifest(duration_s: float = 30.0) -> list[dict[str, Any]]:
    rows = []
    for c in build_conditions(duration_s):
        row = {
            "condition_id": c["condition_id"],
            "sweep": c["sweep"],
            "sweep_value": c["sweep_value"],
        }
        row.update(asdict(c["params"]))
        rows.append(row)
    return rows
