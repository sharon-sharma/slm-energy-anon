"""
Validates the per-sample energy attribution against a high-accuracy reference.

The benchmark's --calibrate-n N --calibrate-reps R option runs N randomly
chosen items per (model, dataset) R times back to back in a dedicated energy
window (greedy decoding, so the R repetitions are identical computations).
Window net energy / R is the reference per-sample energy of that item
(error ~ counter refresh period x power / (R x latency), i.e. < 1 % for
R = 50 on MMLU-length samples).

This script joins those references to the attributed estimates of the same
items from the main (generative, greedy-for-MC) pass and reports, per
(model, dataset): mean signed error, MAPE, median APE, Pearson/Spearman
correlation, for both the power-weighted attribution (headline per-sample
column) and the time-weighted fallback.
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths
from common.load_results import load_all_benchmark_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    base = args.results_dir or str(slm_paths.home_dir() / "combined_results")
    files = glob.glob(os.path.join(base, "energy_calibration_*.csv"))
    if not files:
        print("No energy_calibration_*.csv found (run the benchmark with --calibrate-n > 0).")
        return
    ref = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    res = load_all_benchmark_results(results_dir=args.results_dir, scoring="generative")
    res = res[res["Run_Number"] == 1]
    m = ref.merge(res[["Model", "Dataset", "Item_ID", "GPU_Energy_Joules_IdleCorrected",
                       "GPU_Energy_Joules_IdleCorrected_TimeAttr", "Latency_ms", "Decoding"]],
                  on=["Model", "Dataset", "Item_ID"], how="inner")
    if "Decoding" in m.columns:
        sampled = ~m["Decoding"].astype(str).isin(["greedy"])
        if sampled.any():
            print(f"Note: {sampled.sum()} items come from sampled-decoding passes; their main-run output can "
                  "differ from the greedy reference, so expect extra error for those datasets.")
    rows = []
    for (model, ds), g in m.groupby(["Model", "Dataset"]):
        r = g["Reference_Net_Energy_J"].values
        row = {"Model": model, "Dataset": ds, "n_items": len(g),
               "reference_mean_J": r.mean(), "reference_latency_ms": g["Mean_Latency_ms"].mean()}
        for label, col in [("power", "GPU_Energy_Joules_IdleCorrected"),
                           ("time", "GPU_Energy_Joules_IdleCorrected_TimeAttr")]:
            e = g[col].values
            row[f"{label}_mean_signed_err_%"] = 100 * (e.mean() - r.mean()) / r.mean()
            row[f"{label}_MAPE_%"] = 100 * np.mean(np.abs(e - r) / np.abs(r))
            row[f"{label}_MdAPE_%"] = 100 * np.median(np.abs(e - r) / np.abs(r))
            row[f"{label}_pearson"] = np.corrcoef(e, r)[0, 1] if len(g) > 2 else np.nan
            row[f"{label}_spearman"] = pd.Series(e).rank().corr(pd.Series(r).rank()) if len(g) > 2 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows).round(4)
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))
    out = Path(args.out) if args.out else slm_paths.metrics_dir() / "energy_attribution_validation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
