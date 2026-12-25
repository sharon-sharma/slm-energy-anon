"""
Bootstrap confidence intervals over items.

For every model x task x scoring method, the items (questions, problems,
articles) are resampled with replacement B times (default 1,000) and the 95%
percentile interval is reported for

  * mean net GPU energy per item (J)
  * capability (accuracy / pass@1 / ROUGE-L / exact match)
  * CPE = capability / energy, and CPE above the task's floor

Every item is first averaged over runs (energy and score), so the interval
reflects which items happen to be in the benchmark, not run-to-run noise
(that is reported separately as *_RunStd by average_metric_calc.py).

The bootstrap is *paired*: within a task, the same resampled item set is used
for every model.  This also gives intervals for differences between two models
on the same items (bootstrap_ci_energy_diff.csv / bootstrap_ci_capability_diff.csv),
e.g. "is OLMo-1B really cheaper than MobileLLM-1B on PIQA?".

Per-item energy is the attributed value GPU_Energy_Joules_IdleCorrected (each
energy window's exact net energy split over its items); the attribution
conserves each window's total, so the mean over items equals the exact
window-based mean that average_metric_calc.py reports.

Capability per item uses the same rules as the scoring scripts:
  MMLU / PIQA / Social IQA, loglik       argmax of LL_Choices (acc; acc_norm = per byte for PIQA / Social IQA)
  MMLU, generative                        accuracyMMLU.extract_answer
  PIQA / Social IQA, generative           tasks.extract_choice_number
  HumanEval                               metrics/humaneval_per_item.csv (run accuracyHumanEval.py first)
  NQ-Open                                 accuracyQA exact match against every accepted answer
  Summarization                           ROUGE-L F1 (rouge_score, with stemming)

Usage (after the benchmark results are in combined_results and accuracyHumanEval.py has run):
    python Code/Metric_Code/bootstrap_ci.py                  # B = 1000, seed 0
    python Code/Metric_Code/bootstrap_ci.py --n-boot 1000 --seed 0 --results-dir results_final/combined_results
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import paths as slm_paths  # noqa: E402
from common.load_results import load_all_benchmark_results  # noqa: E402
from common.tasks import extract_choice_number, load_dataset_file  # noqa: E402

TASK_OF = {  # Dataset_Type -> (task label, capability metric, floor)
    "mmlu": ("MMLU", "accuracy", 1 / 4),
    "piqa": ("PIQA", "accuracy", 1 / 2),
    "social_iqa": ("SocialIQA", "accuracy", 1 / 3),
    "code_generation": ("HumanEval", "pass@1", 0.05),
    "text_summarization": ("Summarization", "rougeL", 0.05),
    "question_answer": ("QA", "exact_match", 0.0),
}
ENERGY_COL = "GPU_Energy_Joules_IdleCorrected"


# ------------------------------------------------------------------ per-item capability
def cap_loglik(df: pd.DataFrame, dtype: str) -> pd.Series:
    ll = df["LL_Choices"].map(json.loads)
    if dtype == "mmlu":  # options are single letters: acc
        pred = ll.map(lambda v: int(np.argmax(v)))
    else:  # PIQA / Social IQA: acc_norm (per byte)
        nb = df["LL_Cont_Bytes"].map(json.loads)
        pred = pd.Series([int(np.argmax(np.array(a) / np.maximum(np.array(b), 1))) for a, b in zip(ll, nb)],
                         index=df.index)
    return (pred == pd.to_numeric(df["Gold_Index"]).astype(int)).astype(float)


def cap_generative_mc(df: pd.DataFrame, dtype: str) -> pd.Series:
    if dtype == "mmlu":
        from accuracyMMLU import extract_answer
        pred = df["Generated_Output"].map(extract_answer)
        gold = df["Expected_Output"].astype(str).str.strip().str.upper()
        return (pred == gold).astype(float)
    k = 2 if dtype == "piqa" else 3
    pred = df["Generated_Output"].map(lambda t: extract_choice_number(t, k))
    gold = df["Expected_Output"].astype(str).str.strip()
    return (pred.astype("Int64").astype(str) == gold).astype(float)


def cap_qa(df: pd.DataFrame, dataset_path: str) -> pd.Series:
    from accuracyQA import first_answer, normalize, reference_answers
    by_id, by_q = reference_answers(load_dataset_file(dataset_path))
    refs = df["Item_ID"].astype(str).map(by_id)
    out = []
    for gen, rs in zip(df["Generated_Output"], refs):
        if not isinstance(rs, list) or not rs:
            out.append(np.nan)
            continue
        a = normalize(first_answer(gen))
        out.append(float(any(a == normalize(r) for r in rs)))
    return pd.Series(out, index=df.index)


def cap_rouge(df: pd.DataFrame) -> pd.Series:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    gen = df["Generated_Output"].fillna("").astype(str)
    ref = df["Expected_Output"].astype(str)
    return pd.Series([sc.score(r, g)["rougeL"].fmeasure for r, g in zip(ref, gen)], index=df.index)


def cap_humaneval(df: pd.DataFrame, per_item_path: Path) -> pd.Series:
    he = pd.read_csv(per_item_path)
    he["passed"] = he["result_sanitized"].astype(str).eq("passed").astype(float)
    key = he.set_index(["Model", "Run_Number", "task_id"])["passed"]
    idx = pd.MultiIndex.from_arrays([df["Model"], df["Run_Number"], df["Item_ID"].astype(str)])
    return pd.Series(key.reindex(idx).values, index=df.index)


def item_table(df: pd.DataFrame, args) -> pd.DataFrame:
    """One row per model x task x scoring x item: energy and capability averaged over runs."""
    parts = []
    for (dtype, scoring), g in df.groupby(["Dataset_Type", "Scoring_Method"]):
        if dtype not in TASK_OF:
            continue
        g = g.copy()
        if scoring == "loglik":
            g["cap"] = cap_loglik(g, dtype)
        elif dtype in ("mmlu", "piqa", "social_iqa"):
            g["cap"] = cap_generative_mc(g, dtype)
        elif dtype == "question_answer":
            g["cap"] = cap_qa(g, args.qa_dataset)
        elif dtype == "text_summarization":
            print(f"  scoring ROUGE-L for {len(g):,} summaries ...", flush=True)
            g["cap"] = cap_rouge(g)
        elif dtype == "code_generation":
            g["cap"] = cap_humaneval(g, Path(args.metrics_dir) / "humaneval_per_item.csv")
        task, metric, floor = TASK_OF[dtype]
        g["Task"], g["Metric"], g["Floor"] = task, metric, floor
        parts.append(g)
    x = pd.concat(parts, ignore_index=True)
    n_nan = x["cap"].isna().sum()
    if n_nan:
        print(f"WARNING: {n_nan} rows have no capability score and are dropped")
        x = x[x["cap"].notna()]
    return (x.groupby(["Task", "Metric", "Floor", "Scoring_Method", "Model", "Item_ID"], as_index=False)
             .agg(energy=(ENERGY_COL, "mean"), cap=("cap", "mean"), runs=("Run_Number", "nunique")))


# ------------------------------------------------------------------ bootstrap
def pct(a, lo, hi):
    return np.percentile(a, lo, axis=-1), np.percentile(a, hi, axis=-1)


def bootstrap(items: pd.DataFrame, n_boot: int, seed: int, level: float):
    lo_q, hi_q = 50 - level / 2, 50 + level / 2
    rows, ediff, cdiff = [], [], []
    rng = np.random.default_rng(seed)
    for (task, metric, floor, scoring), g in items.groupby(["Task", "Metric", "Floor", "Scoring_Method"]):
        E = g.pivot(index="Item_ID", columns="Model", values="energy")
        C = g.pivot(index="Item_ID", columns="Model", values="cap")
        keep = E.notna().all(axis=1) & C.notna().all(axis=1)   # items present for every model
        E, C = E[keep], C[keep]
        n = len(E)
        # paired resampling: one count matrix (B x n), shared by all models of this task
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float32)
        bE = counts @ E.to_numpy(np.float64) / n          # B x models
        bC = counts @ C.to_numpy(np.float64) / n
        models = list(E.columns)
        for j, m in enumerate(models):
            e, c = E[m].mean(), C[m].mean()
            cpe_b = bC[:, j] / bE[:, j]
            cpf_b = np.maximum(bC[:, j] - floor, 0) / bE[:, j]
            r = {"Task": task, "Scoring_Method": scoring, "Model": m, "Metric": metric, "Floor": round(floor, 4),
                 "N_Items": n, "N_Boot": n_boot, "CI_Level": level,
                 "Energy_J": e, "Capability": c,
                 "CPE": c / e, "CPE_Above_Floor": max(c - floor, 0) / e}
            for name, b in [("Energy_J", bE[:, j]), ("Capability", bC[:, j]), ("CPE", cpe_b),
                            ("CPE_Above_Floor", cpf_b)]:
                r[f"{name}_lo"], r[f"{name}_hi"] = pct(b, lo_q, hi_q)
            # share of resamples in which the model clears the floor
            r["P_Above_Floor"] = float((bC[:, j] > floor).mean())
            rows.append(r)
        for (i, a), (k, b) in combinations(enumerate(models), 2):
            for out, B, M in [(ediff, bE, E), (cdiff, bC, C)]:
                d = B[:, i] - B[:, k]
                lo, hi = pct(d, lo_q, hi_q)
                out.append({"Task": task, "Scoring_Method": scoring, "Model_A": a, "Model_B": b,
                            "Diff_A_minus_B": M[a].mean() - M[b].mean(), "Diff_lo": lo, "Diff_hi": hi,
                            "CI_excludes_0": bool(lo > 0 or hi < 0), "N_Items": n})
    return pd.DataFrame(rows), pd.DataFrame(ediff), pd.DataFrame(cdiff)


def main():
    ap = argparse.ArgumentParser(description="Bootstrap 95% CIs over items for energy, capability and CPE")
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--metrics-dir", type=str, default=None)
    ap.add_argument("--qa-dataset", type=str, default=None, help="default: Datasets/QuestionAnswer.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=95.0)
    args = ap.parse_args()
    args.metrics_dir = args.metrics_dir or str(slm_paths.metrics_dir())
    args.qa_dataset = args.qa_dataset or str(slm_paths.datasets_dir() / "QuestionAnswer.csv")
    Path(args.metrics_dir).mkdir(parents=True, exist_ok=True)

    df = load_all_benchmark_results(results_dir=args.results_dir)
    items = item_table(df, args)
    ci, ediff, cdiff = bootstrap(items, args.n_boot, args.seed, args.level)

    out = Path(args.metrics_dir)
    ci.round(6).to_csv(out / "bootstrap_ci.csv", index=False)
    ediff.round(6).to_csv(out / "bootstrap_ci_energy_diff.csv", index=False)
    cdiff.round(6).to_csv(out / "bootstrap_ci_capability_diff.csv", index=False)
    pd.set_option("display.width", 250)
    show = ci[["Task", "Scoring_Method", "Model", "N_Items", "Energy_J", "Energy_J_lo", "Energy_J_hi",
               "Capability", "Capability_lo", "Capability_hi"]]
    print(show.round(4).to_string(index=False))
    print(f"\nSaved {out / 'bootstrap_ci.csv'}, bootstrap_ci_energy_diff.csv, bootstrap_ci_capability_diff.csv "
          f"(B = {args.n_boot}, seed {args.seed}, {args.level:g}% percentile intervals)")


if __name__ == "__main__":
    main()
