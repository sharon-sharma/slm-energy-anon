"""Build Datasets/Summarization.csv from the official CNN/DailyMail test split."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = "abisee/cnn_dailymail"
CONFIG = "3.0.0"
SPLIT = "test"
N_TEST = 11490
HERE = Path(__file__).resolve().parent


def load_from_hub(revision=None):
    """Download the test split with huggingface_hub."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(REPO, revision=revision)
    sha = info.sha
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", revision=sha)
                   if f.startswith(f"{CONFIG}/{SPLIT}-") and f.endswith(".parquet"))
    if not files:
        raise RuntimeError(f"No {CONFIG}/{SPLIT}-*.parquet files found in {REPO}@{sha}")
    frames = [pd.read_parquet(hf_hub_download(REPO, f, repo_type="dataset", revision=sha)) for f in files]
    return pd.concat(frames, ignore_index=True), sha, files


def load_with_datasets(revision=None):
    from datasets import load_dataset

    ds = load_dataset(REPO, CONFIG, split=SPLIT, revision=revision)
    return ds.to_pandas(), revision or "unknown (loaded via datasets)", []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=0, help="Keep a fixed random subset of this many articles (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--revision", type=str, default=None, help="Pin a specific HF commit sha (default: latest)")
    ap.add_argument("--out", type=str, default=str(HERE / "Summarization.csv"))
    args = ap.parse_args()

    try:
        df, sha, files = load_from_hub(args.revision)
        method = "huggingface_hub parquet"
    except ImportError:
        df, sha, files = load_with_datasets(args.revision)
        method = "datasets.load_dataset"

    # verify this is exactly the official test split
    expected = set((HERE / "cnn_dailymail_test_ids.txt").read_text().split())
    got = set(df["id"].astype(str))
    if len(df) != N_TEST or got != expected:
        raise SystemExit(
            f"Downloaded split does not match the official test list: {len(df)} rows, "
            f"{len(got & expected)} of {len(expected)} expected ids present. Not writing the CSV."
        )
    print(f"Verified: {len(df)} articles, ids identical to the official CNN/DailyMail test list.")

    out = df.rename(columns={"article": "text", "highlights": "summary"})[["id", "text", "summary"]]
    if args.sample and args.sample < len(out):
        out = out.sample(n=args.sample, random_state=args.seed).sort_index()
    out.to_csv(args.out, index=False)

    digest = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    prov = {
        "dataset": "CNN/DailyMail",
        "hf_repo": REPO,
        "config": CONFIG,
        "split": SPLIT,
        "hf_revision": sha,
        "files": files,
        "download_method": method,
        "rows_in_split": len(df),
        "rows_written": len(out),
        "sample": args.sample or "all",
        "seed": args.seed if args.sample else None,
        "verified_against": "abisee/cnn-dailymail url_lists/all_test.txt @ b15ad0a (SHA-1 of URLs)",
        "columns": {"text": "article", "summary": "highlights"},
        "csv_sha256": digest,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "citation": [
            "Hermann et al. (2015). Teaching Machines to Read and Comprehend. NeurIPS.",
            "See, Liu & Manning (2017). Get To The Point: Summarization with Pointer-Generator Networks. ACL.",
        ],
        "license": "Apache-2.0",
    }
    Path(args.out).with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"Wrote {len(out)} rows to {args.out}\nProvenance: {Path(args.out).with_suffix('.provenance.json')}")


if __name__ == "__main__":
    main()
