"""
Average latency / energy per model and per model x dataset x scoring method.

Headline energy column: GPU_Net_Energy_per_Sample_J

* New results (energy windows): sum of the idle-corrected net energy of every
  window / number of samples.  This is exact up to the counter's own accuracy
  -- it does not depend on how a window's energy is split between its
  samples.
* Run-1 results (per-sample counter reads, no windows): mean of the
  *unclipped* per-sample idle-corrected energy, GPU_Energy_Joules -
  idle_W * latency_s.  (The stored GPU_Energy_Joules_IdleCorrected column was
  clipped at 0 per sample, which inflated the short-task averages by
  70-150 %.)  Note that run-1 latency still contains the monitor-thread
  wait, so these legacy numbers remain approximate.

Spread:
  *_Std            standard deviation over samples (per-sample values are
                   attributed estimates for the new results -- see paper)
  *_RunStd         standard deviation of the per-run means (needs --num-runs > 1)
  *_WindowStd      standard deviation over energy windows of the per-sample
                   energy in that window (window net / samples in window)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results

NUMERIC_FIELDS = [
    "Latency_ms",
    "CPU_Energy_Joules",
    "CPU_Power_Watts",
    "CPU_Usage_Percent",
    "GPU_Energy_Joules",
    "GPU_Idle_Power_Watts",
    "GPU_Energy_Joules_IdleCorrected",
    "GPU_Energy_Joules_IdleCorrected_TimeAttr",
    "GPU_Energy_Joules_IdleCorrected_Unclipped",
    "GPU_Energy_per_Token",
    "GPU_Energy_per_Output_Token",
    "GPU_Power_Watts",
    "GPU_Utilization_Percent",
    "Input_Tokens",
    "Output_Tokens",
]
STD_FIELDS = ["Latency_ms", "GPU_Energy_Joules_IdleCorrected", "GPU_Net_Energy_per_Sample_J"]
GROUP = ["Model", "Dataset", "Dataset_Type", "Scoring_Method"]


def add_legacy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """For run-1 rows (no Energy_Window_ID) derive the unclipped idle-corrected energy."""
    df = df.copy()
    if "Energy_Window_ID" not in df.columns:
        df["Energy_Window_ID"] = np.nan
    legacy = df["Energy_Window_ID"].isna()
    if legacy.any() and {"GPU_Energy_Joules", "GPU_Idle_Power_Watts", "Latency_ms"} <= set(df.columns):
        df.loc[legacy, "GPU_Energy_Joules_IdleCorrected_Unclipped"] = (
            df.loc[legacy, "GPU_Energy_Joules"] - df.loc[legacy, "GPU_Idle_Power_Watts"] * df.loc[legacy, "Latency_ms"] / 1000.0
        )
    return df


def net_energy_per_sample(g: pd.DataFrame) -> pd.Series:
    """Exact (window-based) or legacy (unclipped) mean net energy per sample, and its spreads."""
    out = {}
    if g["Energy_Window_ID"].notna().all():
        w = g.groupby("Energy_Window_ID").agg(net=("Window_Net_Energy_J", "first"), n=("Window_Net_Energy_J", "size"))
        out["GPU_Net_Energy_per_Sample_J"] = w["net"].sum() / w["n"].sum()
        out["GPU_Net_Energy_per_Sample_J_WindowStd"] = (w["net"] / w["n"]).std()
        out["Num_Energy_Windows"] = len(w)
        out["Energy_Method"] = "window_exact"
        out["Mean_Window_Duration_s"] = g.groupby("Energy_Window_ID")["Window_Duration_s"].first().mean()
        if "Energy_Attribution" in g.columns:
            out["Share_Power_Attributed"] = (g["Energy_Attribution"] == "power").mean()
    elif "GPU_Energy_Joules_IdleCorrected_Unclipped" in g.columns:
        out["GPU_Net_Energy_per_Sample_J"] = g["GPU_Energy_Joules_IdleCorrected_Unclipped"].mean()
        out["Energy_Method"] = "legacy_per_sample_unclipped"
    return pd.Series(out)


def summarise(df: pd.DataFrame, keys) -> pd.DataFrame:
    present = [f for f in NUMERIC_FIELDS if f in df.columns]
    means = df.groupby(keys)[present].mean()
    counts = df.groupby(keys).size().rename("Num_Observations")
    stds = df.groupby(keys)[[f for f in STD_FIELDS if f in df.columns]].std().add_suffix("_Std")
    exact = df.groupby(keys + ["Run_Number"]).apply(net_energy_per_sample)
    # average the exact per-sample energy over runs; spread over runs
    num_exact = exact.select_dtypes("number")
    lvl = list(range(len(keys)))
    exact_mean = num_exact.groupby(level=lvl).mean()
    exact_runstd = num_exact[["GPU_Net_Energy_per_Sample_J"]].groupby(level=lvl).std().add_suffix("_RunStd")
    method = exact["Energy_Method"].groupby(level=lvl).first() if "Energy_Method" in exact else None
    lat_run = df.groupby(keys + ["Run_Number"])["Latency_ms"].mean().groupby(level=lvl).std().rename("Latency_ms_RunStd")
    runs = df.groupby(keys)["Run_Number"].nunique().rename("Num_Runs")
    res = pd.concat([means, counts, stds, exact_mean, exact_runstd, lat_run, runs], axis=1)
    if method is not None:
        res["Energy_Method"] = method
    return res.reset_index()


def main():
    ap = argparse.ArgumentParser(description="Average latency/energy per model and model x dataset")
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--out-by-model", type=str, default=None)
    ap.add_argument("--out-by-model-dataset", type=str, default=None)
    args = ap.parse_args()

    df = add_legacy_columns(load_all_benchmark_results(results_dir=args.results_dir))
    if "Run_Number" not in df.columns:
        df["Run_Number"] = 1

    by_md = summarise(df, GROUP)
    # The per-model summary pools datasets, which mixes very different tasks; it is
    # kept for continuity but the paper should report per model x dataset numbers.
    by_m = summarise(df, ["Model", "Scoring_Method"])

    pd.set_option("display.width", 250)
    print("\n=== PER MODEL x DATASET x SCORING ===")
    show = [c for c in GROUP + ["Num_Observations", "Latency_ms", "GPU_Net_Energy_per_Sample_J",
                                "GPU_Energy_Joules_IdleCorrected", "Energy_Method"] if c in by_md.columns]
    print(by_md[show].round(4).to_string(index=False))

    out_m = Path(args.out_by_model) if args.out_by_model else slm_paths.metrics_dir() / "energy_summary_by_model.csv"
    out_md = (Path(args.out_by_model_dataset) if args.out_by_model_dataset
              else slm_paths.metrics_dir() / "energy_summary_by_model_dataset.csv")
    out_m.parent.mkdir(parents=True, exist_ok=True)
    by_m.round(6).to_csv(out_m, index=False)
    by_md.round(6).to_csv(out_md, index=False)
    print(f"\nSaved: {out_m}\nSaved: {out_md}")


if __name__ == "__main__":
    main()
