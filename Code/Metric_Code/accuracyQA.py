"""
Scorer for closed-book QA on NaturalQuestions-Open (Datasets/QuestionAnswer.csv,
built by Datasets/prepare_nq_open.py).

NQ-Open lists every accepted answer for a question (column `Answers`, a JSON
list, e.g. ["Thomas Edison", "Edison"]).  A prediction is compared against all
of them, as in the NQ-Open literature (Lee et al., 2019; lm-eval `nq_open`):

  exact_match   normalised answer == any normalised reference   <- headline (qa_em)
  f1            max token-level F1 over the references
  contains      any normalised reference occurs inside the normalised full
                generation (lenient; reported as a diagnostic only)

Normalisation is the SQuAD one (lower-case, strip punctuation and articles,
collapse whitespace).  The "answer" is the first line of the generation, cut at
the first sentence end, which matches the benchmark's newline stopping rule.

Older results files (run 1, the annotator-per-row QuestionAnswer.csv without an
`Answers` column) are still handled: references are then grouped by question.
"""

import argparse
import json
import re
import string
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results
from common.tasks import load_dataset_file


def normalize(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    common = Counter(p) & Counter(r)
    same = sum(common.values())
    if not p or not r:
        return float(p == r)
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(r)
    return 2 * prec * rec / (prec + rec)


def first_answer(gen: str) -> str:
    g = str(gen).strip().split("\n")[0]
    g = re.split(r"(?<=[.!?])\s", g)[0]
    return g


def _key(q) -> str:
    """Join key between results rows and dataset rows (whitespace-insensitive)."""
    return " ".join(str(q).split())[:200]


def _aliases(cell):
    try:
        v = json.loads(cell)
        if isinstance(v, list):
            return [str(x) for x in v if str(x).strip()]
    except (TypeError, ValueError):
        pass
    return [str(cell)] if pd.notna(cell) and str(cell).strip() else []


def reference_answers(data: pd.DataFrame):
    """Return ({id: [answers]}, {question: [answers]})."""
    data = data[data["Question"].notna()]
    by_q = {}
    if "Answers" in data.columns:  # NQ-Open: all accepted answers on one row
        refs = data["Answers"].map(_aliases)
    else:  # run-1 file: one annotator answer per row
        refs = data["Answer"].map(_aliases)
    for q, rs in zip(data["Question"], refs):
        bucket = by_q.setdefault(_key(q), [])
        bucket.extend(r for r in rs if r not in bucket)
    by_id = dict(zip(data["id"].astype(str), refs)) if "id" in data.columns else {}
    return by_id, {k: v for k, v in by_q.items() if v}


def main():
    ap = argparse.ArgumentParser(description="EM / F1 for closed-book QA (NQ-Open)")
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    df = load_all_benchmark_results(results_dir=args.results_dir, scoring="generative")
    qa = df[df["Dataset_Type"].isin(["question_answer", "qa"])].copy()
    if len(qa) == 0:
        print("No QA rows found.")
        return
    data = load_dataset_file(args.dataset or str(slm_paths.datasets_dir() / "QuestionAnswer.csv"))
    by_id, by_q = reference_answers(data)

    refs = qa["Item_ID"].astype(str).map(by_id) if "Item_ID" in qa.columns and by_id else pd.Series(index=qa.index, dtype=object)
    missing = refs.isna()
    refs[missing] = qa.loc[missing, "Input"].map(_key).map(by_q)
    qa["refs"] = refs
    n_noref = qa["refs"].isna().sum()
    qa = qa[qa["refs"].notna()]
    if n_noref:
        print(f"{n_noref} rows have no reference answer in {args.dataset or 'QuestionAnswer.csv'} and are skipped "
              f"(results from a different QA file?)")
    if len(qa) == 0:
        print("No QA rows could be matched to reference answers.")
        return

    qa["ans"] = qa["Generated_Output"].map(first_answer)
    qa["em"] = [max(normalize(a) == normalize(r) for r in rs) for a, rs in zip(qa["ans"], qa["refs"])]
    qa["f1"] = [max(f1(a, r) for r in rs) for a, rs in zip(qa["ans"], qa["refs"])]
    qa["contains"] = [any(normalize(r) and f" {normalize(r)} " in f" {normalize(g)} " for r in rs)
                      for g, rs in zip(qa["Generated_Output"], qa["refs"])]
    table = qa.groupby("Model").agg(exact_match=("em", "mean"), f1=("f1", "mean"),
                                    contains=("contains", "mean"), n=("em", "size")).round(4).reset_index()
    table["qa_em"] = table["exact_match"]   # headline capability (used by CPE.py)
    table["qa_f1"] = table["f1"]
    print(table.to_string(index=False))
    out = Path(args.out) if args.out else slm_paths.metrics_dir() / "accuracy_qa.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
