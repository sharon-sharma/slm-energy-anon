"""
Generative accuracy for the numbered-choice commonsense tasks.

* PIQA (real; 2 choices, Dataset_Type "piqa")
* Social IQA (3 choices, Dataset_Type "social_iqa")

The gold choice is read from Expected_Output / Gold_Index. Results in an older
format (Expected_Output = answer text) are matched to SocialIQA.csv by context.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results
from common.tasks import extract_choice_number, extract_choice_strict

TASKS = {"piqa": ("PIQA", 2), "social_iqa": ("SocialIQA", 3)}


def legacy_social_iqa(df: pd.DataFrame, truth_path: Path) -> pd.DataFrame:
    truth = pd.read_csv(truth_path)
    truth["_ctx"] = truth["context"].astype(str).str[:200]
    n_labels = truth.groupby("_ctx")["label"].nunique()
    unambiguous = n_labels[n_labels == 1].index
    truth = truth[truth["_ctx"].isin(unambiguous)].drop_duplicates("_ctx")
    m = df.assign(_ctx=df["Input"].astype(str).str[:200]).merge(truth[["_ctx", "label"]], on="_ctx", how="inner")
    dropped = len(df) - len(m)
    if dropped:
        print(f"legacy Social IQA: {dropped} rows dropped (ambiguous or unmatched context)")
    m["Expected_Output"] = m["label"].astype(int).astype(str)
    m["Dataset_Type"] = "social_iqa"
    return m


def score(df: pd.DataFrame, dtype: str) -> pd.DataFrame:
    label, k = TASKS[dtype]
    valid = [str(i) for i in range(1, k + 1)]
    df = df.copy().reset_index(drop=True)
    df["pred"] = df["Generated_Output"].apply(lambda t: extract_choice_number(t, k))
    df["pred_strict"] = df["Generated_Output"].apply(lambda t: extract_choice_strict(t, valid))
    gold = df["Expected_Output"].astype(str).str.strip()
    df["correct"] = df["pred"].astype("Int64").astype(str) == gold
    df["correct_strict"] = df["pred_strict"].astype(str) == gold
    rows = []
    for model, g in df.groupby("Model"):
        row = {
            "Model": model,
            "Task": label,
            "accuracy": round(g["correct"].mean(), 4),
            "accuracy_strict": round(g["correct_strict"].mean(), 4),
            "valid_answer_rate": round(g["pred"].notna().mean(), 4),
            "n": len(g),
            "majority_choice_baseline": round(gold[g.index].value_counts(normalize=True).max(), 4),
        }
        share = g["pred"].value_counts(normalize=True)
        for i in range(1, k + 1):
            row[f"pred_share_{i}"] = round(float(share.get(i, 0.0)), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Generative accuracy for PIQA / Social IQA")
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--social-iqa-path", type=str, default=None,
                    help="Ground truth for older-format results (default Datasets/SocialIQA.csv)")
    ap.add_argument("--out", type=str, default=None, help="default metrics/accuracy_piqa.csv")
    args = ap.parse_args()

    df = load_all_benchmark_results(results_dir=args.results_dir, scoring="generative")
    metrics_dir = Path(args.out).parent if args.out else slm_paths.metrics_dir()

    # Older format: Dataset_Type "social_iqa" with the answer text in Expected_Output.
    is_legacy = df["Dataset_Type"].isin(["social_iqa", "social_reasoning"]) & \
        ~df["Expected_Output"].astype(str).str.strip().isin(["1", "2", "3"])
    if is_legacy.any():
        truth = Path(args.social_iqa_path) if args.social_iqa_path else slm_paths.datasets_dir() / "SocialIQA.csv"
        df = pd.concat([df[~is_legacy], legacy_social_iqa(df[is_legacy], truth)])

    for dtype, (label, _) in TASKS.items():
        sub = df[df["Dataset_Type"] == dtype]
        if len(sub) == 0:
            print(f"No {label} rows found.")
            continue
        table = score(sub, dtype)
        print(f"\n=== {label} generative accuracy ===\n{table.to_string(index=False)}")
        out = Path(args.out) if (args.out and dtype == "piqa") else metrics_dir / f"accuracy_{label.lower()}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        # keep the column name used by CPE.py / graph.py
        table.rename(columns={"accuracy": f"{label.lower()}_accuracy"}).to_csv(out, index=False)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
