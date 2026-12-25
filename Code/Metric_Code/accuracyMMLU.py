import argparse
import sys
from pathlib import Path

import pandas as pd
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results
from common.tasks import extract_choice_strict


def extract_answer(text):
    if not isinstance(text, str):
        return None

    # 0. Normalize
    t = text.strip()

    # 1. Strip chat / XML-ish tags: <assistant>, <end>, </user>, etc.
    t = re.sub(r"<[^>\n]+>", " ", t)

    # 2. Strong explicit patterns (highest priority)
    strong_patterns = [
        r"final answer[:\s]*([A-D])",
        r"correct answer[:\s]*([A-D])",
        r"the answer is[:\s]*([A-D])",
        r"answer[:\s]*([A-D])",
    ]
    for p in strong_patterns:
        m = re.search(p, t, re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 3. Medium-strength patterns: (C), "C.", "C:"
    mid_patterns = [
        r"\(([A-D])\)",  # (C)
        r"\b([A-D])\s*\.",  # C.
        r"\b([A-D])\s*:",  # C:
    ]
    for p in mid_patterns:
        m = re.search(p, t, re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # 4. Last standalone letter A–D on its own line

    line_letters = re.findall(
        r"^\s*([A-D])\s*$",
        t,
        flags=re.MULTILINE | re.IGNORECASE,
    )
    if line_letters:
        return line_letters[-1].upper()

    # 5. Very conservative fallback:
    tokens = re.findall(r"\b([A-D])\b", t, flags=re.IGNORECASE)
    if tokens:
        return tokens[-1].upper()

    return None


# --- Accuracy checker, looped over every model in the results ---
def check_accuracy(results_dir=None, out_path=None):
    """Generative MMLU accuracy.

    Reports, per model:
      mmlu_accuracy         -- run 1's lenient layered-regex extractor (kept for continuity)
      mmlu_accuracy_strict  -- the first token of the generation must be A-D
      valid_answer_rate     -- share of generations from which a letter could be extracted (lenient)
      pred_share_A..D       -- distribution of predicted letters (position-bias diagnostic)
      majority_letter_baseline -- accuracy of always answering the most common gold letter
    """
    df = load_all_benchmark_results(results_dir=results_dir, scoring="generative")
    mmlu_df = df[df["Dataset_Type"] == "mmlu"].copy()
    if len(mmlu_df) == 0:
        print("No mmlu rows found -- did the MMLU benchmark run?")
        return

    mmlu_df["predicted"] = mmlu_df["Generated_Output"].apply(extract_answer)
    mmlu_df["predicted_strict"] = mmlu_df["Generated_Output"].apply(
        lambda t: extract_choice_strict(t, ["A", "B", "C", "D"])
    )
    mmlu_df["Expected_Output"] = mmlu_df["Expected_Output"].astype(str).str.strip().str.upper()
    mmlu_df["correct"] = mmlu_df["predicted"] == mmlu_df["Expected_Output"]
    mmlu_df["correct_strict"] = mmlu_df["predicted_strict"] == mmlu_df["Expected_Output"]

    rows = []
    for model, subset in mmlu_df.groupby("Model"):
        total = len(subset)
        correct = int(subset["correct"].sum())
        accuracy = correct / total if total else 0.0
        row = {
            "Model": model,
            "mmlu_accuracy": round(accuracy, 4),
            "mmlu_total": total,
            "mmlu_correct": correct,
            "mmlu_accuracy_strict": round(subset["correct_strict"].mean(), 4),
            "valid_answer_rate": round(subset["predicted"].notna().mean(), 4),
            "valid_answer_rate_strict": round(subset["predicted_strict"].notna().mean(), 4),
            "majority_letter_baseline": round(subset["Expected_Output"].value_counts(normalize=True).max(), 4),
        }
        share = subset["predicted"].value_counts(normalize=True)
        for L in "ABCD":
            row[f"pred_share_{L}"] = round(float(share.get(L, 0.0)), 4)
        if "Hit_Max_New_Tokens" in subset.columns:
            row["hit_max_new_tokens_rate"] = round(subset["Hit_Max_New_Tokens"].astype(bool).mean(), 4)
        rows.append(row)
        print(f"\n=== {model} === acc {accuracy:.4f} (strict {row['mmlu_accuracy_strict']:.4f}), "
              f"valid {row['valid_answer_rate']:.3f}, predicted-letter shares "
              f"{[row[f'pred_share_{L}'] for L in 'ABCD']}")

    out_csv = Path(out_path) if out_path else slm_paths.metrics_dir() / "accuracy_mmlu.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved MMLU accuracy to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MMLU accuracy (generative scoring) for every model")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    check_accuracy(results_dir=args.results_dir, out_path=args.out)
