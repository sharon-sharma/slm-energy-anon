import argparse
import sys
from pathlib import Path

import pandas as pd
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results


# Summarization.csv is the official CNN/DailyMail v3.0.0 test split (built by
# Datasets/prepare_cnn_dailymail.py): normal, cased text and reference highlights,
# so ROUGE is computed on the raw generation.  (The stopword-stripped ROUGE variant
# was only needed for the old pre-processed Kaggle file and has been removed.)


def compute_rouge_for_model(df: pd.DataFrame) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    acc = {k: [] for k in ["rouge1", "rouge2", "rougeL"]}

    for _, row in df.iterrows():
        reference = str(row["Expected_Output"])
        generated = str(row["Generated_Output"]) if pd.notna(row["Generated_Output"]) else ""
        scores = scorer.score(reference, generated)
        for k in ["rouge1", "rouge2", "rougeL"]:
            acc[k].append(scores[k].fmeasure)

    n = len(df)
    out = {k: round(sum(v) / n, 4) if n else 0.0 for k, v in acc.items()}
    out["empty_output_rate"] = round(df["Generated_Output"].fillna("").astype(str).str.strip().eq("").mean(), 4)
    if "Hit_Max_New_Tokens" in df.columns:
        out["hit_max_new_tokens_rate"] = round(df["Hit_Max_New_Tokens"].astype(bool).mean(), 4)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="ROUGE-1/2/L for every model's summarization outputs"
    )
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    df = load_all_benchmark_results(results_dir=args.results_dir, scoring="generative")
    summ_df = df[df["Dataset_Type"] == "text_summarization"].copy()
    if len(summ_df) == 0:
        print(
            "No text_summarization rows found -- did the Summarization benchmark run?"
        )
        return

    rows = []
    for model in summ_df["Model"].unique():
        subset = summ_df[summ_df["Model"] == model]
        metrics = compute_rouge_for_model(subset)
        print(f"\n=== ROUGE Summary: {model} ===")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")
        rows.append({"Model": model, **metrics})

    out_csv = (
        Path(args.out)
        if args.out
        else slm_paths.metrics_dir() / "accuracy_summarization.csv"
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved summarization ROUGE scores to {out_csv}")


if __name__ == "__main__":
    main()
