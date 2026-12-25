# Workload, Not Size: Characterizing the Energy Efficiency of Small Language Models

Anonymous replication package for the paper under review. It contains the benchmark harness and
prompts, the six benchmark files, the scoring and analysis code, the figure scripts, and all
measurements: per-item outputs, latency and energy for every inference, GPU thermal logs, and the
aggregated results behind every number in the paper.

## Contents

```
Code/
  gpu_energy_benchmark.py      benchmark harness: runs each model on each task, measures latency
                               and GPU energy (NVML energy counter, idle-subtracted windows)
  common/                      task settings, energy monitor, log-likelihood scoring, paths
  Metric_Code/                 scoring (pass@1, accuracy, ROUGE-L, exact match), CPE,
                               bootstrap confidence intervals, energy per TFLOP, variance
                               decomposition, thermal summary, node-to-node check
  tools/                       code-version stamp and GPU thermal logger
scripts/run_scoring.sh         scores all tasks and builds the metrics from raw benchmark output
Datasets/                      the six benchmark files, their sources, and preparation scripts
results/
  results_final_l40s/          NVIDIA L40S, 3 runs
    combined_results/          per-item outputs and measurements, one zip per model, and the
                               run metadata (model revisions, idle power, settings)
    thermal/                   GPU temperature, clock, power and throttle logs
    metrics/                   aggregated results
  results_final_h100/          NVIDIA H100 NVL, 1 run (same layout; per-item files as CSV)
  node_check_earlier_l40s/     earlier 3-run L40S experiment of six models on other nodes,
                               used only for the node-to-node check
figures/
  make_figures.py              Figures 2 to 8 from the metrics folders
  make_overview.py             Figure 1
graph.py                       radar charts used by run_scoring.sh
requirements.txt
secrets.env.example            template for a Hugging Face token (gated models)
```

## Setup

Python 3.10 or newer and an NVIDIA GPU with NVML.

```
pip install -r requirements.txt torch
cp secrets.env.example secrets.env    # add a Hugging Face token for gated models (Llama 3.2, Gemma)
```

The benchmark files used in the paper are in `Datasets/`; `Datasets/README.md` lists the source
and split of each. MMLU, NQ-Open and CNN/DailyMail can also be rebuilt with the `prepare_*.py`
scripts. Prompts are built from these files by the templates in `Code/gpu_energy_benchmark.py`;
the template used for each item is recorded in the `Prompt_Template` column of the per-item
results.

## Running the benchmark

```
python Code/gpu_energy_benchmark.py --models qwen3-1.7b --datasets Datasets/*.csv --num-runs 3
```

`--models all` runs all twelve models in one job; the paper ran one model per job.

Each model runs in its own job with no other work on the GPU. The settings used in the paper
are the defaults (bfloat16, batch size 1, 5 s energy windows, 10 s idle measurement, 3 warm-up
items), and both scoring methods run by default. Per-item results are written to
`results_final/combined_results/`. Then score and aggregate:

```
bash scripts/run_scoring.sh
```

## Reproducing the paper's numbers and figures

Each per-item row records the item, prompt template, generated output, input and output tokens, latency,
energy window and attributed energy. All reported numbers come from the CSV files in
`results/*/metrics/`, which `scripts/run_scoring.sh` builds from the per-item files, for example
`energy_summary_by_model_dataset.csv` (energy, latency, tokens), `cpe_results_loglik.csv`
(capability and CPE), `bootstrap_ci*.csv` (confidence intervals),
`variance_decomposition.csv`, `energy_per_tflop.csv` and `gpu_thermal_summary.csv`.

```
python figures/make_figures.py results/results_final_l40s/metrics figures/out
python figures/make_overview.py
```

The node-to-node check in the Threats to Validity section compares two L40S experiments on the
per-item outputs:

```
python Code/Metric_Code/node_check.py results/results_final_l40s results/node_check_earlier_l40s
```

Cluster host names in the run metadata are replaced by `node01` to `node08`, and file paths by
relative paths.
