#!/usr/bin/env bash
# Post-benchmark pipeline: score every task, aggregate energy, compute CPE and
# the consistency analyses, build the summary JSON and the radar charts.
# Run from the repo root after the benchmark jobs have copied their
# benchmark_results_*.csv into $SLM_HOME_DIR/combined_results (default
# results_final/combined_results).
#
# HumanEval executes model-generated code: run this on a compute node / container.
set -euo pipefail
cd "$(dirname "$0")/.."

python Code/Metric_Code/accuracyHumanEval.py
python Code/Metric_Code/accuracyMMLU.py
python Code/Metric_Code/accuracyPIQA.py          # PIQA + Social IQA (generative)
python Code/Metric_Code/accuracy_loglik.py       # MMLU / PIQA / Social IQA (log-likelihood)
python Code/Metric_Code/accuracySummarization.py
python Code/Metric_Code/accuracyQA.py            # NQ-Open exact match / F1
python Code/Metric_Code/bootstrap_ci.py          # 95% CIs over items (1,000 resamples); needs humaneval_per_item.csv
python Code/Metric_Code/average_metric_calc.py
python Code/Metric_Code/CPE.py
python Code/Metric_Code/energy_per_tflop.py --out "${SLM_HOME_DIR:-results_final}/metrics/energy_per_tflop.csv"
python Code/Metric_Code/consistency_analysis.py --scoring generative
python Code/Metric_Code/consistency_analysis.py --scoring loglik
python Code/Metric_Code/energy_attribution_validation.py || true   # only if --calibrate-n was used
python Code/Metric_Code/build_summary.py
python graph.py --protocol generative
python graph.py --protocol loglik || true
