import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results

import numpy as np

# Per-sample energy used for the variance decomposition.  For new (windowed)
# results this is the attributed per-sample net energy; for run-1 results the
# unclipped per-sample value is derived on the fly (see average_metric_calc.py).
ENERGY_COLUMN_FALLBACKS = [
    "GPU_Energy_Joules_IdleCorrected_Unclipped",
    "GPU_Energy_Joules_IdleCorrected",
    "GPU_Energy_Joules",
    "CPU_Energy_Joules",
]


def rank_correlation(metrics_dir: Path, out_dir: Path, cpe_file: str = "cpe_results.csv"):
    cpe_path = metrics_dir / cpe_file
    suffix = "" if cpe_file == "cpe_results.csv" else "_" + Path(cpe_file).stem.replace("cpe_results_", "")
    if not cpe_path.exists():
        print(f"Skipping rank correlation: missing {cpe_path} (run CPE.py first)")
        return
    cpe_df = pd.read_csv(cpe_path)

    for value_col, out_name in [
        ("CPE", f"rank_correlation_by_cpe{suffix}.csv"),
        ("Capability", f"rank_correlation_by_capability{suffix}.csv"),
        ("Energy_Joules", f"rank_correlation_by_energy{suffix}.csv"),
    ]:
        wide = cpe_df.pivot_table(index="Model", columns="Task", values=value_col)
        if wide.shape[1] < 2:
            print(f"Skipping {out_name}: fewer than 2 tasks with {value_col} data")
            continue
        corr = wide.corr(method="spearman")
        out_path = out_dir / out_name
        corr.round(4).to_csv(out_path)
        print(f"\n=== Spearman rank correlation across tasks (by {value_col}) ===")
        print(corr.round(3).to_string())
        print(f"Saved: {out_path}")
        off_diag = corr.where(
            ~pd.DataFrame(
                [[i == j for j in corr.columns] for i in corr.index],
                index=corr.index,
                columns=corr.columns,
            )
        )
        if off_diag.notna().any().any():
            print(
                f"  Range across task pairs: {off_diag.min().min():.3f} to {off_diag.max().max():.3f} "
                f"(closer to 1.0 = rankings agree; near 0 or negative = rankings do NOT agree)"
            )


def eta_squared(df: pd.DataFrame, value_col: str, factor_col: str) -> dict:
    clean = df[[value_col, factor_col]].dropna()
    grand_mean = clean[value_col].mean()
    ss_total = ((clean[value_col] - grand_mean) ** 2).sum()
    group_stats = clean.groupby(factor_col)[value_col].agg(["mean", "count"])
    ss_between = (group_stats["count"] * (group_stats["mean"] - grand_mean) ** 2).sum()
    eta_sq = (ss_between / ss_total) if ss_total > 0 else float("nan")
    return {
        "Factor": factor_col,
        "Eta_Squared": round(eta_sq, 4),
        "N_Groups": len(group_stats),
        "N_Observations": len(clean),
    }


def variance_decomposition(results_dir, out_dir: Path, scoring: str = "generative"):
    from average_metric_calc import add_legacy_columns

    df = load_all_benchmark_results(results_dir=results_dir)
    mc_types = {"mmlu", "piqa", "social_iqa", "social_reasoning"}
    is_mc = df["Dataset_Type"].isin(mc_types)
    if scoring == "generative":
        df = df[df["Scoring_Method"] == "generative"]
    else:  # loglik protocol: MC tasks from the loglik passes, all other tasks from generation
        df = df[(is_mc & (df["Scoring_Method"] == "loglik")) | (~is_mc & (df["Scoring_Method"] == "generative"))]
    df = add_legacy_columns(df)
    if "GPU_Energy_Joules_IdleCorrected_Unclipped" in df.columns and df["Energy_Window_ID"].notna().any():
        # mixed or new results: use attributed values where windows exist
        new = df["Energy_Window_ID"].notna()
        df.loc[new, "GPU_Energy_Joules_IdleCorrected_Unclipped"] = df.loc[new, "GPU_Energy_Joules_IdleCorrected"]
    df["Model_x_Dataset"] = df["Model"].astype(str) + "|" + df["Dataset"].astype(str)
    energy_col = next((c for c in ENERGY_COLUMN_FALLBACKS if c in df.columns), None)
    if energy_col is None:
        print(
            f"Skipping variance decomposition: none of {ENERGY_COLUMN_FALLBACKS} found in results"
        )
        return

    # Energy spans ~3 orders of magnitude across tasks, so the decomposition is
    # reported on the raw scale (dominated by the long-generation tasks) and on
    # log10 scale (relative differences); the Model x Dataset cell factor gives
    # the share explained by both together incl. their interaction.
    pos = df[df[energy_col] > 0].copy()
    pos["log10_energy"] = np.log10(pos[energy_col])
    rows = []
    for scale, frame, col in [("raw", df, energy_col), ("log10", pos, "log10_energy")]:
        for factor in ["Model", "Dataset", "Model_x_Dataset"]:
            r = eta_squared(frame, col, factor)
            r["Scale"] = scale
            rows.append(r)
    out_df = pd.DataFrame(rows)
    out_df.insert(1, "Energy_Metric", energy_col)
    print(f"(log10 scale drops {len(df) - len(pos)} non-positive per-sample values)")

    print(f"\n=== Variance decomposition of {energy_col} (one-way eta-squared) ===")
    print(out_df.to_string(index=False))
    raw = out_df[out_df["Scale"] == "raw"]
    model_eta = raw.loc[raw["Factor"] == "Model", "Eta_Squared"].iloc[0]
    dataset_eta = raw.loc[raw["Factor"] == "Dataset", "Eta_Squared"].iloc[0]
    if dataset_eta > model_eta:
        print(
            f"  Dataset/task explains more variance ({dataset_eta:.1%}) than Model choice ({model_eta:.1%}) "
            f"-- supports 'task type matters more than model selection'."
        )
    else:
        print(
            f"  Model explains more variance ({model_eta:.1%}) than Dataset/task ({dataset_eta:.1%}) "
            f"-- does NOT support 'task type matters more than model selection' as stated; "
            f"model choice is the bigger driver here."
        )

    out_path = out_dir / ("variance_decomposition.csv" if scoring == "generative" else f"variance_decomposition_{scoring}.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Rank-correlation and variance-decomposition analysis"
    )
    parser.add_argument("--metrics-dir", type=str, default=None)
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Dir with benchmark_results_*.csv (default: home combined_results)",
    )
    parser.add_argument("--scoring", choices=["generative", "loglik"], default="generative",
                        help="Which CPE protocol / per-sample rows to analyse")
    args = parser.parse_args()

    metrics_dir = (
        Path(args.metrics_dir) if args.metrics_dir else slm_paths.metrics_dir()
    )
    cpe_file = "cpe_results.csv" if args.scoring == "generative" else "cpe_results_loglik.csv"
    rank_correlation(metrics_dir, metrics_dir, cpe_file)
    # The per-sample decomposition covers all tasks; for the loglik protocol the
    # MC rows come from the loglik passes and the rest from generative rows.
    variance_decomposition(args.results_dir, metrics_dir, scoring=args.scoring)


if __name__ == "__main__":
    main()
