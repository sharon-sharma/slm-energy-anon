# Replication Package: Workload, Not Size: Characterizing the Energy Efficiency of Small Language Models

This repository contains the replication package for the paper **"Workload, Not Size: Characterizing the Energy Efficiency of Small Language Models."** It includes the benchmark code, the six benchmark datasets, the scoring and analysis scripts, and all measurements from the NVIDIA L40S and H100 GPUs.

## 🗂️ Project Structure

```text
📦 replication-package
 ┣ 📜 README.md                       # This documentation file
 ┣ 📜 requirements.txt                # Python dependencies
 ┣ 📜 secrets.env.example             # Template for a Hugging Face token
 ┣ 📜 graph.py                        # Radar charts of capability per model
 ┣ 📂 Datasets/                       # The six benchmark datasets and preparation scripts
 ┣ 📂 results/                        # All measurements (per item and aggregated)
 ┃ ┣ 📂 results_final_l40s/           # NVIDIA L40S, 3 runs
 ┃ ┣ 📂 results_final_h100/           # NVIDIA H100 NVL, 1 run
 ┃ ┗ 📂 node_check_earlier_l40s/      # Earlier L40S runs used for the node-to-node check
 ┣ 📂 figures/                        # Scripts that draw the figures in the paper
 ┣ 📂 scripts/
 ┃ ┗ 📜 run_scoring.sh                # Runs all scoring and analysis scripts in order
 ┗ 📂 Code/
 ┃ ┣ 📜 gpu_energy_benchmark.py       # Runs the models and measures latency and GPU energy
 ┃ ┣ 📂 common/                       # Task prompts, energy measurement, shared helpers
 ┃ ┣ 📂 Metric_Code/                  # Scoring, capability per energy, statistics
 ┃ ┗ 📂 tools/                        # GPU temperature logger and code-version stamp
```

## Components Overview

### 1. Datasets (`Datasets/`)
MMLU, PIQA, Social IQA, HumanEval, NQ-Open, and CNN/DailyMail as used in the paper. `Datasets/README.md` gives the source and split of each. MMLU, NQ-Open, and CNN/DailyMail can be rebuilt with the `prepare_*.py` scripts.

### 2. Benchmark (`Code/gpu_energy_benchmark.py`, `Code/common/`)
Runs each model on each benchmark at batch size 1 and records the output, tokens, latency, and GPU energy of every item. Energy is read from the NVML energy counter over windows of at least 5 s, with idle power subtracted. Multiple-choice tasks are scored by both generation and log-likelihood.

### 3. Scoring and Analysis (`Code/Metric_Code/`)
* `accuracy*.py`: capability per task (accuracy, pass@1, exact match, ROUGE-L).
* `average_metric_calc.py`: mean energy and latency per model and task.
* `CPE.py`: capability per energy above the capability floor.
* `bootstrap_ci.py`: 95% bootstrap confidence intervals over items.
* `consistency_analysis.py`: variance decomposition and rank correlations.
* `energy_per_tflop.py`: energy per unit of estimated compute.
* `thermal_summary.py`: GPU temperature, clock, and power-limit summary.
* `node_check.py`: compares energy between L40S nodes.

### 4. Results (`results/`)
Each GPU folder contains `combined_results/` (per-item outputs and measurements, and the run metadata), `thermal/` (GPU logs), and `metrics/` (the aggregated results behind every number in the paper).

### 5. Figures (`figures/`)
`make_figures.py` draws Figures 2 to 5, 7, and 8 from the metrics, and `make_overview.py` draws Figure 1.

## How to Run

```bash
pip install -r requirements.txt torch
cp secrets.env.example secrets.env && source secrets.env    # needed for Llama 3.2 and Gemma
python Code/gpu_energy_benchmark.py --models qwen3-1.7b --datasets Datasets/*.csv --num-runs 3
bash scripts/run_scoring.sh
python figures/make_figures.py results/results_final_l40s/metrics figures/out
```
