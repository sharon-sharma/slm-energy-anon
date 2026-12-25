"""
Capability-per-Energy (CPE) = capability / mean net GPU energy per sample.

Two capability "protocols" are written side by side so the paper can decide
later which to report (both use the same energy-per-sample definition, and
each multiple-choice capability is paired with the energy of the *same*
inference procedure that produced it):

  cpe_results.csv          generative protocol  (MC tasks answered by constrained generation)
  cpe_results_loglik.csv   log-likelihood protocol (MC tasks scored by option log-likelihood;
                           non-MC tasks are identical to the generative file)

Each also gets an *_above_floor.csv version that drops model x task rows at
or below the task's chance / minimum capability floor.

Energy (default): GPU_Net_Energy_per_Sample_J from average_metric_calc.py --
window-exact for new results, unclipped per-sample for run-1 results.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths

# (task label, metric file, capability column, dataset types it applies to, scoring method, floor)
GENERATIVE_SOURCES = [
    ("HumanEval", "accuracy_humaneval.csv", "pass@1", ["code_generation"], "generative", 0.05),
    ("PIQA", "accuracy_piqa.csv", "piqa_accuracy", ["piqa"], "generative", 1 / 2),
    ("SocialIQA", "accuracy_socialiqa.csv", "socialiqa_accuracy", ["social_iqa", "social_reasoning"], "generative", 1 / 3),
    ("MMLU", "accuracy_mmlu.csv", "mmlu_accuracy", ["mmlu"], "generative", 1 / 4),
    ("Summarization", "accuracy_summarization.csv", "rougeL", ["text_summarization"], "generative", 0.05),
    # NQ-Open exact match: guessing scores ~0, so the floor is 0 (any correct answer counts)
    ("QA", "accuracy_qa.csv", "qa_em", ["question_answer"], "generative", 0.0),
]
LOGLIK_REPLACEMENTS = {
    "PIQA": ("PIQA", "accuracy_piqa_loglik.csv", "piqa_accuracy", ["piqa"], "loglik", 1 / 2),
    "SocialIQA": ("SocialIQA", "accuracy_socialiqa_loglik.csv", "socialiqa_accuracy", ["social_iqa"], "loglik", 1 / 3),
    "MMLU": ("MMLU", "accuracy_mmlu_loglik.csv", "mmlu_accuracy", ["mmlu"], "loglik", 1 / 4),
}
DEFAULT_ENERGY = "GPU_Net_Energy_per_Sample_J"


def compute(sources, energy_df, energy_col, metrics_dir):
    rows = []
    for task, fname, cap_col, dtypes, scoring, floor in sources:
        cap_path = metrics_dir / fname
        if not cap_path.exists():
            print(f"  skip {task} ({scoring}): {fname} not found")
            continue
        cap = pd.read_csv(cap_path)
        if cap_col not in cap.columns:
            print(f"  skip {task}: column {cap_col} not in {fname}")
            continue
        en = energy_df[energy_df["Dataset_Type"].isin(dtypes) & (energy_df["Scoring_Method"] == scoring)]
        merged = cap[["Model", cap_col]].merge(en[["Model", "Dataset", energy_col]], on="Model", how="inner")
        for _, r in merged.iterrows():
            e = r[energy_col]
            rows.append({
                "Model": r["Model"],
                "Task": task,
                "Dataset": r["Dataset"],
                "Scoring_Method": scoring,
                "Capability": r[cap_col],
                "Capability_Floor": round(floor, 4),
                "Above_Capability_Floor": bool(r[cap_col] > floor),
                "Energy_Joules": e,
                "Energy_Metric": energy_col,
                "CPE": r[cap_col] / e if e and e > 0 else float("nan"),
                # capability above chance per joule: comparable across tasks with different floors
                "CPE_Above_Floor": max(r[cap_col] - floor, 0.0) / e if e and e > 0 else float("nan"),
            })
    return pd.DataFrame(rows)


def write(df, out_csv: Path):
    if df.empty:
        print(f"Nothing to write for {out_csv.name}")
        return
    df = df.round(6)
    df.to_csv(out_csv, index=False)
    df[df["Above_Capability_Floor"]].to_csv(out_csv.parent / f"{out_csv.stem}_above_floor.csv", index=False)
    print(f"\n=== {out_csv.name} ===")
    print(df[["Model", "Task", "Scoring_Method", "Capability", "Energy_Joules", "CPE", "Above_Capability_Floor"]]
          .to_string(index=False))
    dropped = df[~df["Above_Capability_Floor"]]
    if len(dropped):
        print(f"{len(dropped)} row(s) at/below the capability floor (excluded from *_above_floor.csv)")


def main():
    ap = argparse.ArgumentParser(description="Capability-per-Energy for every model x task")
    ap.add_argument("--metrics-dir", type=str, default=None)
    ap.add_argument("--energy-column", type=str, default=DEFAULT_ENERGY)
    ap.add_argument("--exclude-qa", action="store_true", help="Leave closed-book QA (NQ-Open EM) out")
    ap.add_argument("--include-qa", action="store_true", help=argparse.SUPPRESS)  # old flag; QA is now on by default
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    metrics_dir = Path(args.metrics_dir) if args.metrics_dir else slm_paths.metrics_dir()
    energy_path = metrics_dir / "energy_summary_by_model_dataset.csv"
    if not energy_path.exists():
        print(f"Missing {energy_path}. Run average_metric_calc.py first.")
        return
    energy_df = pd.read_csv(energy_path)
    if args.energy_column not in energy_df.columns:
        print(f"{args.energy_column} not in {energy_path}; available: {list(energy_df.columns)}")
        return

    gen_sources = [s for s in GENERATIVE_SOURCES if not (args.exclude_qa and s[0] == "QA")]
    ll_sources = [LOGLIK_REPLACEMENTS.get(s[0], s) for s in gen_sources]

    out = Path(args.out) if args.out else metrics_dir / "cpe_results.csv"
    write(compute(gen_sources, energy_df, args.energy_column, metrics_dir), out)
    write(compute(ll_sources, energy_df, args.energy_column, metrics_dir), out.parent / f"{out.stem}_loglik.csv")


if __name__ == "__main__":
    main()
