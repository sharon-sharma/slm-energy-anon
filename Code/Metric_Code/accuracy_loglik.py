"""
Log-likelihood ("loglik") accuracy for the multiple-choice tasks.

For each item the benchmark stored the summed log-probability of every
answer option (LL_Choices) and the option byte lengths (LL_Cont_Bytes).

  acc       argmax_i LL_i                       (lm-eval "acc")
  acc_norm  argmax_i LL_i / bytes_i             (lm-eval "acc_norm")

For MMLU the options are the single letters " A".." D", so acc == acc_norm
up to ties and acc is the headline number; for PIQA and Social IQA the
options are full answer texts and acc_norm is the conventional headline.

Writes metrics/accuracy_<task>_loglik.csv with the column
<task>_accuracy (= the headline number), so CPE.py can use it directly.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results

TASKS = {
    "mmlu": ("mmlu", "acc"),
    "piqa": ("piqa", "acc_norm"),
    "social_iqa": ("socialiqa", "acc_norm"),
}


def main():
    ap = argparse.ArgumentParser(description="Log-likelihood MC accuracy")
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--metrics-dir", type=str, default=None)
    args = ap.parse_args()
    df = load_all_benchmark_results(results_dir=args.results_dir, scoring="loglik")
    if len(df) == 0:
        print("No loglik rows found (run the benchmark with --scoring loglik or both).")
        return
    metrics_dir = Path(args.metrics_dir) if args.metrics_dir else slm_paths.metrics_dir()
    metrics_dir.mkdir(parents=True, exist_ok=True)

    for dtype, (label, headline) in TASKS.items():
        sub = df[df["Dataset_Type"] == dtype].copy()
        if len(sub) == 0:
            continue
        ll = sub["LL_Choices"].map(json.loads)
        nb = sub["LL_Cont_Bytes"].map(json.loads)
        sub["pred"] = ll.map(lambda v: int(np.argmax(v)))
        sub["pred_norm"] = [int(np.argmax(np.array(a) / np.maximum(np.array(b), 1))) for a, b in zip(ll, nb)]
        gold = sub["Gold_Index"].astype(int)
        sub["correct"] = sub["pred"] == gold
        sub["correct_norm"] = sub["pred_norm"] == gold
        k = ll.map(len).max()
        rows = []
        for model, g in sub.groupby("Model"):
            row = {
                "Model": model,
                "acc": round(g["correct"].mean(), 4),
                "acc_norm": round(g["correct_norm"].mean(), 4),
                "n": len(g),
                "headline_metric": headline,
            }
            row[f"{label}_accuracy"] = row[headline]
            # per-run spread if several runs exist (loglik is deterministic, so this is a sanity check)
            if "Run_Number" in g.columns and g["Run_Number"].nunique() > 1:
                row[f"{headline}_std_over_runs"] = round(
                    g.groupby("Run_Number")["correct" if headline == "acc" else "correct_norm"].mean().std(), 5)
            share = g["pred_norm" if headline == "acc_norm" else "pred"].value_counts(normalize=True)
            for i in range(k):
                row[f"pred_share_{i + 1}"] = round(float(share.get(i, 0.0)), 4)
            rows.append(row)
        table = pd.DataFrame(rows)
        out = metrics_dir / f"accuracy_{label}_loglik.csv"
        table.to_csv(out, index=False)
        print(f"\n=== {label} (loglik) ===\n{table.to_string(index=False)}\nSaved {out}")


if __name__ == "__main__":
    main()
