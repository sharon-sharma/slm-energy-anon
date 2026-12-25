import glob
import os
from typing import Optional

import pandas as pd

from . import paths as slm_paths

ROW_KEY = ["Model", "Dataset", "Scoring_Method", "Run_Number", "Sample_ID"]


def load_all_benchmark_results(
    pattern: str = "benchmark_results_*.csv",
    results_dir: Optional[str] = None,
    scoring: Optional[str] = None,
) -> pd.DataFrame:
    """Load and concatenate every combined-results CSV.

    * Results from run 1 have no Scoring_Method column; they are labelled
      "generative" (that was the only method).
    * If the same row (Model, Dataset, Scoring_Method, Run_Number, Sample_ID)
      appears more than once -- e.g. a job was re-run and both combined CSVs
      are present -- only the most recently written copy is kept.  (Run 1's
      loader sorted by Timestamp but never actually dropped duplicates.)
    * ``scoring`` filters to one scoring method ("generative" / "loglik").
    """
    base = results_dir or str(slm_paths.home_dir() / "combined_results")
    files = sorted(glob.glob(os.path.join(base, pattern)))
    if not files:
        raise FileNotFoundError(
            f"No files matching {pattern} found under {base}. "
            "Did the benchmark jobs finish and copy their combined CSVs to the home dir?"
        )
    # Only empty cells are missing: a generation or reference that is literally "None",
    # "NA" or "N/A" must stay text (pandas would turn it into NaN by default).
    frames = [pd.read_csv(f, low_memory=False, keep_default_na=False, na_values=[""]) for f in files]
    df = pd.concat(frames, ignore_index=True)
    if "Scoring_Method" not in df.columns:
        df["Scoring_Method"] = "generative"
    df["Scoring_Method"] = df["Scoring_Method"].fillna("generative")
    if "Timestamp" in df.columns:
        df = df.sort_values("Timestamp", kind="stable")
    key = [c for c in ROW_KEY if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=key, keep="last").reset_index(drop=True)
    if len(df) < before:
        print(f"load_results: dropped {before - len(df)} duplicated rows (kept the most recent copy)")
    if scoring is not None:
        df = df[df["Scoring_Method"] == scoring].reset_index(drop=True)
    return df
