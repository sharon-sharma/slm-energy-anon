import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths


def load_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def to_nested_dict(df: pd.DataFrame, key_cols, value_cols) -> dict:
    """Turns a flat metrics DataFrame into {key: {col: value, ...}, ...},
    keyed by one column (e.g. Model) or a '|'-joined tuple of columns
    (e.g. Model|Dataset)."""
    out = {}
    for _, row in df.iterrows():
        key = (
            "|".join(str(row[c]) for c in key_cols)
            if len(key_cols) > 1
            else str(row[key_cols[0]])
        )
        out[key] = {c: row[c] for c in value_cols if c in df.columns}
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Build one consolidated summary JSON from the metrics CSVs"
    )
    parser.add_argument("--metrics-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    metrics_dir = (
        Path(args.metrics_dir) if args.metrics_dir else slm_paths.metrics_dir()
    )
    summary = {}

    # --- energy/latency, by model and by model x dataset ---
    by_model = load_csv(metrics_dir / "energy_summary_by_model.csv")
    if by_model is not None:
        keys = [c for c in ["Model", "Scoring_Method"] if c in by_model.columns]
        value_cols = [c for c in by_model.columns if c not in keys]
        summary["by_model"] = to_nested_dict(by_model, keys, value_cols)
        summary["models"] = sorted(by_model["Model"].unique().tolist())

    by_model_dataset = load_csv(metrics_dir / "energy_summary_by_model_dataset.csv")
    if by_model_dataset is not None:
        keys = [c for c in ["Model", "Dataset", "Scoring_Method"] if c in by_model_dataset.columns]
        value_cols = [c for c in by_model_dataset.columns if c not in keys]
        summary["by_model_dataset"] = to_nested_dict(by_model_dataset, keys, value_cols)
        summary["datasets"] = sorted(by_model_dataset["Dataset"].unique().tolist())

    # --- capability, per task (each already safely scored by its own script) ---
    task_files = {
        "mmlu_accuracy_by_model": ("accuracy_mmlu.csv", ["mmlu_accuracy", "mmlu_accuracy_strict", "valid_answer_rate"]),
        "mmlu_loglik_accuracy_by_model": ("accuracy_mmlu_loglik.csv", ["acc", "acc_norm"]),
        "piqa_accuracy_by_model": ("accuracy_piqa.csv", ["piqa_accuracy", "accuracy_strict", "valid_answer_rate"]),
        "piqa_loglik_accuracy_by_model": ("accuracy_piqa_loglik.csv", ["acc", "acc_norm"]),
        "socialiqa_accuracy_by_model": ("accuracy_socialiqa.csv", ["socialiqa_accuracy", "accuracy_strict"]),
        "socialiqa_loglik_accuracy_by_model": ("accuracy_socialiqa_loglik.csv", ["acc", "acc_norm"]),
        "humaneval_metrics_by_model": (
            "accuracy_humaneval.csv",
            ["pass@1", "pass@1_raw", "syntax_rate", "function_defined_rate"],
        ),
        "summarization_rouge_by_model": (
            "accuracy_summarization.csv",
            ["rouge1", "rouge2", "rougeL"],
        ),
        "qa_by_model": ("accuracy_qa.csv", ["exact_match", "f1", "contains", "n"]),
    }
    for summary_key, (fname, value_cols) in task_files.items():
        df = load_csv(metrics_dir / fname)
        if df is not None:
            summary[summary_key] = to_nested_dict(df, ["Model"], value_cols)
        else:
            print(
                f"Note: {fname} not found yet -- run its accuracy script first if you want it in the summary."
            )

    # --- capability-per-energy, if CPE.py has already been run ---
    for key, fname in [("cpe_by_model_task", "cpe_results.csv"), ("cpe_by_model_task_loglik", "cpe_results_loglik.csv")]:
        cpe = load_csv(metrics_dir / fname)
        if cpe is not None:
            summary[key] = cpe.to_dict(orient="records")

    out_path = Path(args.out) if args.out else metrics_dir / "full_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"Saved consolidated summary to {out_path}")
    print(json.dumps(summary, indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
