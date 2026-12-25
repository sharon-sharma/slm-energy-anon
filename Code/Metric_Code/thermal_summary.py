"""Summarise the sidecar logs written by Code/tools/gpu_thermal_log.py.

Only samples where the GPU was busy (utilisation >= 10 %) are counted.  Throttle-reason
bits (NVML clocks-event reasons):
  0x04 software power cap        0x08 hardware slowdown
  0x20 software thermal slowdown 0x40 hardware thermal slowdown   0x80 power brake
Writes metrics/gpu_thermal_summary.csv.
"""
import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import paths as slm_paths

THERMAL = 0x20 | 0x40
HW_SLOW = 0x08 | 0x80
POWER_CAP = 0x04


def summarise(df: pd.DataFrame, label: str) -> dict:
    busy = df[df["util_pct"] >= 10]
    if busy.empty:
        return {"log": label, "busy_samples": 0}
    mask = busy["throttle_mask"]
    known = mask >= 0
    pct = lambda cond: round(100.0 * cond[known].mean(), 3) if known.any() else float("nan")
    return {
        "log": label,
        "gpu": df["gpu"].iloc[0],
        "busy_samples": len(busy),
        "temp_mean_c": round(busy["temp_c"].mean(), 1),
        "temp_p95_c": round(busy["temp_c"].quantile(0.95), 1),
        "temp_max_c": int(busy["temp_c"].max()),
        "sm_clock_median_mhz": int(busy["sm_clock_mhz"].median()),
        "sm_clock_min_mhz": int(busy["sm_clock_mhz"].min()),
        "max_sm_clock_mhz": int(busy["max_sm_clock_mhz"].iloc[0]),
        "pct_thermal_slowdown": pct((mask & THERMAL) > 0),
        "pct_hw_slowdown": pct((mask & HW_SLOW) > 0),
        "pct_power_cap": pct((mask & POWER_CAP) > 0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=str, default=None, help="dir with thermal_*.csv (default: <scratch>/thermal)")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    logs = Path(args.logs) if args.logs else slm_paths.scratch_dir() / "thermal"
    rows = []
    for f in sorted(glob.glob(str(logs / "thermal_*.csv"))):
        try:
            rows.append(summarise(pd.read_csv(f), Path(f).stem))
        except Exception as e:
            print(f"skipping {f}: {e}")
    if not rows:
        print(f"No thermal logs found in {logs}")
        return
    out = pd.DataFrame(rows)
    path = Path(args.out) if args.out else slm_paths.metrics_dir() / "gpu_thermal_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
