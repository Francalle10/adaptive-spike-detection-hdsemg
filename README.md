# adaptive-spike-detection-hdsemg
Bachelor thesis: adaptive spike detection for wearable neural interfaces (DTU)
# Adaptive Spike Detection for HD-sEMG

Bachelor thesis project investigating adaptive post-IPT spike-detection algorithms for wearable neural interfaces.

The project focuses on the spike-detection stage after an Innervation Pulse Train (IPT) has already been obtained. Three detector strategies are been evaluated:

1. **Static K-Means**: Calibration-based two-cluster K-Means with fixed centroids.
2. **Adaptive Threshold**: Memory-weighted online adaptation of background and spike amplitude levels.
3. **Adaptive K-Means**: Repeated two-cluster K-Means adaptation over processing windows.

The main objective is to study the differences between spike-detection accuracy, robustness to changing signal conditions, and computational cost.

## Repository Structure

```text
adaptive-spike-detection-hdsemg/
├── Final_Simulator.html
├── ipt_generator.py
├── detectors.py
├── experiment_config.py
├── run_experiments.py
├── run_final_experiments.py
├── requirements.txt
└── README.md
```

### `Final_Simulator.html`

Interactive browser-based IPT simulator and visualization tool.

It allows different controlled variation of parameters including:

* wrist movement
* firing-rate behaviour
* number of motor units
* simulator SNR parameter
* spike width
* peak-amplitude jitter
* motor-unit interference
* detector window size
* adaptive detector parameters

The simulator can export generated synthetic IPT datasets to JSON.

### `ipt_generator.py`

Python reproduction of the IPT generator used for the quantitative experiments.

The generator uses:

* sampling frequency: `2048 Hz`
* explicit deterministic seeds
* JavaScript-style 32-bit LCG random-number generation
* Box-Muller Gaussian sampling
* Gaussian IPT spike kernels
* motor-unit interference
* additive background noise
* known target-MU discharge times

The generated `combined_ipt` is used as detector input and `ground_truth_samples` contains the target motor-unit reference discharge samples after calibration.

### `detectors.py`

Contains the three spike-detection algorithms used in the experiments:

```text
Static K-Means
Adaptive Threshold
Adaptive K-Means
```

Shared detector settings include:

```text
Calibration period:      1 s
Minimum peak distance:   20 ms
Matching tolerance:      1 sample
K-Means clusters:        2
```

### `experiment_config.py`

Defines the controlled experimental conditions and parameter sweeps used by the experiment pipelines.

### `run_experiments.py`

Development and parameter-selection experiment pipeline.

The default configuration uses:

```text
20 controlled conditions
5 deterministic seeds per condition
100 generated datasets
3 detectors per dataset
300 detector evaluations
```

It automatically generates:

* synthetic datasets
* per-run results
* raw CSV results
* aggregated CSV results
* experiment manifest
* plots

### `run_final_experiments.py`

The detector configurations are frozen as:

```text
Static K-Means
Calibration:             1 s
Peak distance:           20 ms
Matching tolerance:      1 sample

Adaptive Threshold
Window:                  128 samples (62.5 ms)
Alpha:                   0.5
Memory weight:           5

Adaptive K-Means
Window:                  512 samples (250 ms)
Memory weight:           5
```

The default final evaluation uses 10 independent seeds.

## Installation

Clone the repository:

```bash
git clone https://github.com/Francalle10/adaptive-spike-detection-hdsemg.git
cd adaptive-spike-detection-hdsemg
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Required Python packages:

```text
numpy
pandas
scipy
scikit-learn
matplotlib
```

## Interactive Simulator

Open:

```text
Final_Simulator.html
```

directly in a modern web browser.

No Python server is required.

## Quick Test

Run a small smoke test before executing the full experiment pipeline:

```bash
python3 run_experiments.py --quick
```

## Development Experiments

Run the complete development experiment:

```bash
python3 run_experiments.py
```

Run using multiple worker processes:

```bash
python3 run_experiments.py --jobs 4
```

Specify a different number of seeds:

```bash
python3 run_experiments.py --n-seeds 10
```

Disable dataset JSON output:

```bash
python3 run_experiments.py --no-save-json
```

Save full per-motor-unit datasets:

```bash
python3 run_experiments.py --full-json
```

Default output directory:

```text
thesis_results/
```

## Final Thesis Experiments

Run the final independent evaluation:

```bash
python3 run_final_experiments.py
```

Default settings:

```text
Duration:        30 s
Seeds:           10
Worker jobs:     4
Output:          final_thesis_results_corrected/
```

The final run stores:

```text
final_thesis_results_corrected/
├── datasets/
├── per_run/
├── plots/
├── all_results.csv
├── summary_results.csv
└── experiment_manifest.json
```

## Evaluation Metrics

Detector performance is evaluated using one-to-one spike matching.

### Rate of Agreement

```text
RoA = TP / (TP + FP + FN)
```

### Sensitivity

```text
Sensitivity = TP / (TP + FN)
```

### Precision

```text
Precision = TP / (TP + FP)
```

Computational cost is additionally characterized using:

* execution time
* number of K-Means fits

## Reproducibility

Experiments use explicit deterministic random seeds.

For each generated dataset, all detector algorithms operate on the same:

```text
combined_ipt
ground_truth_samples
```

This ensures that detector comparisons are performed under identical simulated signal conditions.

Development experiments and final evaluation use separate seed sets so that detector parameters can be selected before final testing.

## Scope

This project does not implement a complete HD-sEMG decomposition pipeline.

The investigated processing stage is:

```text
HD-sEMG
   ↓
source separation
   ↓
IPT
   ↓
candidate peak extraction
   ↓
adaptive spike detection
   ↓
detected motor-unit discharges
```

The research contribution is focused specifically on adaptive post-IPT spike detection and the trade-off between detection performance and computational requirements.
