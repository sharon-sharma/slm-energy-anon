"""Energy per unit of estimated compute (J per TFLOP) for each model.

This is the first-order split used in the paper (Results, "Same Size, Different
Efficiency"): how much computation a model needs versus how efficiently the GPU
executes it.

Compute is estimated as 2N FLOPs per processed token, where N is the parameter
count of the text model and "processed tokens" = input tokens + generated tokens.
N is read from run_metadata_<model>.json (num_parameters_text, recorded by the
benchmark since the official-MMLU revision; it excludes a vision tower such as
Gemma-3-4B's); for older results the model-card values in PARAMS are used.  This
ignores attention cost and embedding look-ups, so it is only a rough estimate.

For each model we sum, over the three generation-heavy tasks (HumanEval,
NQ-Open, summarization), the mean net energy per item and the mean estimated
compute per item, and divide the two:

    J/TFLOP = sum_task E_task / sum_task (2 N (in_task + out_task) / 1e12)

where E_task, in_task and out_task are the per-item means from
energy_summary_by_model_dataset.csv (generative scoring, averaged over runs).
This is "total energy over total compute"; it weights each task by its compute
per item, so summarization and HumanEval dominate.  The option --per-task-mean
instead averages the three per-task ratios with equal weight (an earlier draft
of the paper used that variant; the model order is the same either way).

Usage:
    python Code/Metric_Code/energy_per_tflop.py --metrics-dir results_final_V3/metrics
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths  # noqa: E402

# Total parameter counts (including embeddings), from the model cards /
# Hugging Face checkpoints of the exact models evaluated.
PARAMS = {
    "mobilellm": 1.01e9,    # facebook/MobileLLM-1B
    "tinyllama": 1.10e9,    # TinyLlama/TinyLlama-1.1B-Chat-v1.0
    "olmo-1b": 1.18e9,      # allenai/OLMo-1B-hf
    "gemma-2b": 2.51e9,     # google/gemma-2b
    "qwen2.5-3b": 3.09e9,   # Qwen/Qwen2.5-3B
    "phi3-mini": 3.82e9,    # microsoft/Phi-3-mini-4k-instruct
    # newer models: model-card values, used only if run_metadata has no count
    "qwen3-1.7b": 1.7e9,    # Qwen/Qwen3-1.7B-Base
    "qwen3-4b": 4.0e9,      # Qwen/Qwen3-4B-Base
    "llama3.2-1b": 1.23e9,  # meta-llama/Llama-3.2-1B
    "llama3.2-3b": 3.21e9,  # meta-llama/Llama-3.2-3B
    "gemma3-1b": 1.0e9,     # google/gemma-3-1b-pt
    "gemma3-4b": 3.9e9,     # google/gemma-3-4b-pt, text decoder only (approx.)
}
NAMES = {"mobilellm": "MobileLLM-1B", "tinyllama": "TinyLlama-1.1B", "olmo-1b": "OLMo-1B",
         "gemma-2b": "Gemma-2B", "qwen2.5-3b": "Qwen2.5-3B", "phi3-mini": "Phi-3-mini",
         "qwen3-1.7b": "Qwen3-1.7B", "qwen3-4b": "Qwen3-4B", "llama3.2-1b": "Llama-3.2-1B",
         "llama3.2-3b": "Llama-3.2-3B", "gemma3-1b": "Gemma-3-1B", "gemma3-4b": "Gemma-3-4B"}


def params_from_metadata(meta_dir: Path) -> dict:
    """{model_key: text-model parameter count} from run_metadata_*.json, where recorded."""
    out = {}
    for f in sorted(meta_dir.glob("run_metadata_*.json")):
        try:
            models = json.loads(f.read_text()).get("models", {})
        except (OSError, ValueError):
            continue
        for key, m in models.items():
            n = m.get("num_parameters_text") or m.get("num_parameters")
            if n:
                out[key] = float(n)
    return out
GEN_TASKS = ["HumanEval.csv", "QuestionAnswer.csv", "Summarization.csv"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metrics-dir", type=str, default=None,
                    help="folder with energy_summary_by_model_dataset.csv (default: results_final/metrics)")
    ap.add_argument("--metadata-dir", type=str, default=None,
                    help="folder with run_metadata_*.json (default: <home>/combined_results)")
    ap.add_argument("--per-task-mean", action="store_true",
                    help="average the per-task ratios instead of total energy / total compute")
    ap.add_argument("--out", type=str, default=None, help="optional CSV to write")
    args = ap.parse_args()

    mdir = Path(args.metrics_dir) if args.metrics_dir else slm_paths.metrics_dir()
    df = pd.read_csv(mdir / "energy_summary_by_model_dataset.csv")
    df = df[(df["Scoring_Method"] == "generative") & df["Dataset"].isin(GEN_TASKS)].copy()

    meta_dir = Path(args.metadata_dir) if args.metadata_dir else slm_paths.home_dir() / "combined_results"
    params = {**PARAMS, **params_from_metadata(meta_dir)}
    source = {m: ("run_metadata" if m in params_from_metadata(meta_dir) else "model card") for m in df["Model"].unique()}
    missing = sorted(set(df["Model"]) - set(params))
    if missing:
        raise SystemExit(f"No parameter count for: {missing}. Add them to PARAMS.")

    df["N"] = df["Model"].map(params)
    df["TFLOP_per_item"] = 2 * df["N"] * (df["Input_Tokens"] + df["Output_Tokens"]) / 1e12
    df["J_per_TFLOP"] = df["GPU_Net_Energy_per_Sample_J"] / df["TFLOP_per_item"]

    rows = []
    for model, g in df.groupby("Model"):
        if len(g) != len(GEN_TASKS):
            print(f"WARNING: {model} has {len(g)} of {len(GEN_TASKS)} tasks")
        pooled = g["GPU_Net_Energy_per_Sample_J"].sum() / g["TFLOP_per_item"].sum()
        rows.append({
            "Model": model,
            "Name": NAMES.get(model, model),
            "Params_B": params[model] / 1e9,
            "Params_Source": source[model],
            "J_per_TFLOP": g["J_per_TFLOP"].mean() if args.per_task_mean else pooled,
            **{f"J_per_TFLOP_{t.replace('.csv', '')}": v
               for t, v in zip(g["Dataset"], g["J_per_TFLOP"])},
        })
    out = pd.DataFrame(rows).sort_values("J_per_TFLOP").round(1)
    label = "mean of per-task ratios" if args.per_task_mean else "total energy / total compute"
    print(f"J per TFLOP ({label}; tasks: {', '.join(t.replace('.csv', '') for t in GEN_TASKS)})")
    print(out.to_string(index=False))
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
